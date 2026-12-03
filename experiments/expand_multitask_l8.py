"""Detached, volume-persisted Expansion A: Fair-Depth 8-Layer 10M Multi-Task + Length Extrapolation.

Tests the 48-try winners (`ncka`, `cka_linear`, `shift_diagmem`) + Pre-LN blind winner (`n31_preln`)
vs `standard_softmax_4h` at 8 layers, 10M params, 200M input positions (50M FineWeb-Edu bytes +
150M synthetic), LR 3e-4, 3 seeds (404/505/606), with NO absolute positional embeddings so 2x/4x
length extrapolation (seq 256/512) has zero untrained positional slots.

Results are written atomically to Modal Volume `llm-layer-discovery-out:/multitask_l8/<key>__s<seed>.json`.

Run (detached):
  modal run --detach experiments/expand_multitask_l8.py
"""
import json
import math
import time
from pathlib import Path
import numpy as np
import modal

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "numpy==2.1.3")
    .add_local_dir(str(ROOT / "src"), remote_path="/root/repo/src")
    .add_local_file(str(ROOT / "data" / "input.txt"), remote_path="/root/repo/data/input.txt")
)
fineweb_vol = modal.Volume.from_name("astra-scale100m-fineweb")
out_vol = modal.Volume.from_name("llm-layer-discovery-out", create_if_missing=True)
app = modal.App("llm-layer-discovery-multitask-l8")


@app.function(
    image=image,
    gpu="L40S",
    volumes={"/data": fineweb_vol, "/out": out_vol},
    timeout=2400,
    retries=0,
    max_containers=8,
)
def run_one(job: dict) -> str:
    import sys
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root/repo")
    from src.engine import Model
    from src.blind_engine import ScaffoldFreeModel

    out_dir = Path("/out/multitask_l8")
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{job['key']}__s{job['seed']}.json"
    if dst.exists():
        print(f"SKIP {dst.name} (already exists)", flush=True)
        return dst.name

    torch.set_float32_matmul_precision("high")
    seed = job["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    seq = 128
    batch = 64
    budget = 10_000_000
    layers = 8
    steps = math.ceil(200_000_000 / (batch * seq) / 4) * 4  # 24416 steps = 200M input positions
    lr = job["lr"]
    tasks = ["lm", "recall", "copy", "count"]

    train_bytes = np.memmap("/data/train.bin", dtype=np.uint8, mode="r")
    test_bytes = np.memmap("/data/test.bin", dtype=np.uint8, mode="r")
    shake_bytes = np.frombuffer(Path("/root/repo/data/input.txt").read_bytes(), dtype=np.uint8)

    def make_batch(task, split, bseed, bsz=64, slen=128, pairs=24, extended=False):
        rng = np.random.default_rng(bseed)
        x = np.zeros((bsz, slen), dtype=np.int64)
        y = np.full_like(x, -100)
        if task in ("lm", "shakespeare"):
            data = train_bytes if (task == "lm" and split == "train") else (test_bytes if task == "lm" else shake_bytes)
            ix = rng.integers(0, len(data) - slen - 1, size=bsz)
            x = np.stack([data[i : i + slen] for i in ix]).astype(np.int64)
            y = np.stack([data[i + 1 : i + slen + 1] for i in ix]).astype(np.int64)
        elif task == "recall":
            qstart = slen - 8 if extended else pairs * 2
            for j in range(bsz):
                keys = rng.choice(32 if pairs == 24 else 64, pairs, replace=False)
                vals = rng.integers(0, 16, pairs)
                x[j, :] = 2
                x[j, : pairs * 2 : 2] = keys + 32
                x[j, 1 : pairs * 2 : 2] = vals + 80
                for k, q in enumerate(rng.integers(0, pairs, 8)):
                    x[j, qstart + k] = keys[q] + 128
                    y[j, qstart + k] = vals[q] + 80
        elif task == "copy":
            start = slen - 8 if extended else 32
            for j in range(bsz):
                vals = rng.integers(0, 16, 32) + 80
                marked = np.sort(rng.choice(32, 8, replace=False))
                x[j, :] = 2
                x[j, :32] = vals
                x[j, marked] = vals[marked] + 32
                x[j, start] = 3
                y[j, start] = vals[marked[0]]
                for k in range(1, 8):
                    x[j, start + k] = vals[marked[k - 1]]
                    y[j, start + k] = vals[marked[k]]
        elif task == "count":
            bits = rng.integers(0, 2, (bsz, slen))
            x = bits + 4
            y = (np.cumsum(bits, axis=1) % 16) + 80
        else:
            raise ValueError(task)
        return torch.as_tensor(x, device="cuda"), torch.as_tensor(y, device="cuda")

    prop = job["proposal"]
    if job["engine"] == "blind":
        raw_model = ScaffoldFreeModel(prop["program"], heads=prop["heads"], budget=budget, layers=layers, vocab=256, max_seq=4 * seq).cuda()
    else:
        raw_model = Model(prop["program"], heads=prop["heads"], budget=budget, layers=layers, vocab=256, max_seq=4 * seq, use_pos=False).cuda()
    nparams = raw_model.nparams
    width = raw_model.width
    model = torch.compile(raw_model)
    opt = torch.optim.AdamW(raw_model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    warmup = max(1, math.ceil(steps * 0.02))

    t0 = time.monotonic()
    model.train()
    curve = []
    for step in range(steps):
        scale = (step + 1) / warmup if step < warmup else 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        for g in opt.param_groups:
            g["lr"] = lr * scale
        x, y = make_batch(tasks[step % 4], "train", 1000000 + seed * 1000000 + step, batch, seq)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), ignore_index=-100)
        if not torch.isfinite(loss):
            rec = dict(key=job["key"], seed=seed, status="failed", error=f"nonfinite at step {step}")
            dst.write_text(json.dumps(rec))
            out_vol.commit()
            return dst.name
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        if step % 4000 == 0 or step == steps - 1:
            curve.append({"step": step, "train_loss": float(loss.item()), "elapsed": time.monotonic() - t0})
            if step % 8000 == 0:
                print(f"[{job['key']} s{seed}] step {step}/{steps} loss={loss.item():.4f} ({time.monotonic()-t0:.1f}s)", flush=True)

    torch.cuda.synchronize()
    train_sec = time.monotonic() - t0

    tests = [
        ("lm", "lm", seq, 24, False),
        ("shakespeare", "shakespeare", seq, 24, False),
        ("recall", "recall", seq, 24, False),
        ("copy", "copy", seq, 24, False),
        ("count", "count", seq, 24, False),
        ("recall_2x", "recall", 2 * seq, 24, True),
        ("copy_2x", "copy", 2 * seq, 24, True),
        ("recall_4x", "recall", 4 * seq, 24, True),
        ("copy_4x", "copy", 4 * seq, 4 * seq // 4 if False else 24, True),
        ("recall_hard", "recall", seq, 48, False),
    ]
    raw_model.eval()
    metrics = {}
    with torch.no_grad():
        for ti, (name, task, length, pairs, extended) in enumerate(tests):
            loss_sum, corr, tot = 0.0, 0, 0
            micro = max(1, 64 // (length // seq))
            for j in range(8):
                x, y = make_batch(task, "test", 90000000 + ti * 10000 + j, 64, length, pairs=pairs, extended=extended)
                for off in range(0, 64, micro):
                    xx, yy = x[off : off + micro], y[off : off + micro]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = raw_model(xx)
                    loss_sum += F.cross_entropy(logits.float().reshape(-1, 256), yy.reshape(-1), ignore_index=-100, reduction="sum").item()
                    mask = yy != -100
                    corr += ((logits.argmax(-1) == yy) & mask).sum().item()
                    tot += mask.sum().item()
            metrics[name + "_loss"] = loss_sum / tot
            metrics[name + "_accuracy"] = corr / tot

    comp4 = (metrics["lm_loss"] / math.log(256) + sum(metrics[t + "_loss"] / math.log(16) for t in ("recall", "copy", "count"))) / 4.0
    comp10 = sum(metrics[name + "_loss"] / math.log(256 if task in ("lm", "shakespeare") else 16) for name, task, *_ in tests) / len(tests)
    rec = dict(
        key=job["key"], name=prop["name"], engine=job["engine"], seed=seed, status="ok",
        budget=budget, layers=layers, params=nparams, width=width, lr=lr, steps=steps,
        train_positions=steps * batch * seq, train_seconds=train_sec, comp4=comp4, comp10=comp10,
        metrics=metrics, curve=curve, device=torch.cuda.get_device_name(),
    )
    dst.write_text(json.dumps(rec))
    out_vol.commit()
    print(
        f"DONE {job['key']:20s} s{seed}: comp4={comp4:.4f} comp10={comp10:.4f} "
        f"lm={metrics['lm_loss']:.4f} sh={metrics['shakespeare_loss']:.4f} "
        f"rec={metrics['recall_accuracy']*100:.1f}% copy={metrics['copy_accuracy']*100:.1f}% cnt={metrics['count_accuracy']*100:.1f}% "
        f"rec2x={metrics['recall_2x_accuracy']*100:.1f}% copy2x={metrics['copy_2x_accuracy']*100:.1f}% ({train_sec:.1f}s)",
        flush=True,
    )
    return dst.name


@app.local_entrypoint()
def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from src.engine import baselines, discovered_programs
    from src.blind_engine import blind_discovered_programs

    candidates = [
        ("standard_softmax_4h", "scaffold", baselines()["standard_softmax_4h"], 3e-4),
        ("ncka", "scaffold", discovered_programs()["ncka"], 3e-4),
        ("cka_linear", "scaffold", discovered_programs()["cka_linear"], 3e-4),
        ("shift_diagmem", "scaffold", discovered_programs()["shift_diagmem"], 3e-4),
        ("n31_preln", "blind", blind_discovered_programs()["n31_preln"], 3e-4),
    ]
    jobs = [dict(key=k, engine=e, proposal=p, lr=lr, seed=s) for k, e, p, lr in candidates for s in (404, 505, 606)]
    handles = [run_one.spawn(j) for j in jobs]
    meta_path = ROOT / "results" / "multitask_l8_calls.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps({"expected": len(jobs), "call_ids": [h.object_id for h in handles]}, indent=2))
    print(f"Spawned {len(handles)} L40S fair-depth 8-layer 10M jobs. Saved to {meta_path}", flush=True)
