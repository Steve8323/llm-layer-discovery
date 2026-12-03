"""Expansion 1: Modern 6-Layer Pre-LN RoPE + SwiGLU + SDPA Transformer on Multi-Task + 2x/4x Extrapolation.

Drops all 6 strictly parameter-matched layers (`standard`, `ncka_exact`, `cka_linear`, `cka_dw`,
`shift_diagmem`, `ncka_diagmem`) into a modern 6-layer RoPE + RMSNorm + SwiGLU + PyTorch SDPA
architecture (~2.7M params, dim=192, 4 heads) and evaluates on:
  - TinyShakespeare held-out byte LM (seq=128) & zero-shot 2x length LM (seq=256)
  - 24-pair Associative Recall, Selective Copy, Mod-16 Prefix Counting
  - 2x & 4x Context Length Extrapolation (Recall 2x/4x, Copy 2x/4x at seq=256/512)
  - Hard 48-pair Associative Recall (2x memory capacity OOD)
  - Full step-by-step evaluation learning curves (steps-to-target speedup vs Standard RoPE Attention)

Runs on CUDA, Apple Silicon MPS, or CPU.
Usage:
  python -m experiments.expand_modern_multitask --seeds 404 505 606
"""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from src.modern_gpt import ModernGPT
from src.harness import _get_splits

ROOT = Path(__file__).resolve().parent.parent
TASKS = ["lm", "recall", "copy", "count"]


def make_batch(task: str, split: str, seed: int, batch: int, seq: int, device: str, pairs: int = 24, extended: bool = False):
    rng = np.random.default_rng(seed)
    x = np.zeros((batch, seq), dtype=np.int64)
    y = np.full_like(x, -100)
    if task == "lm":
        data = np.frombuffer(_get_splits()[split], dtype=np.uint8)
        ix = rng.integers(0, len(data) - seq - 1, size=batch)
        x = np.stack([data[i : i + seq] for i in ix]).astype(np.int64)
        y = np.stack([data[i + 1 : i + seq + 1] for i in ix]).astype(np.int64)
    elif task == "recall":
        qstart = seq - 8 if extended else pairs * 2
        for j in range(batch):
            keys = rng.choice(32 if pairs == 24 else 64, pairs, replace=False)
            vals = rng.integers(0, 16, pairs)
            x[j, :] = 2
            x[j, : pairs * 2 : 2] = keys + 32
            x[j, 1 : pairs * 2 : 2] = vals + 80
            for k, q in enumerate(rng.integers(0, pairs, 8)):
                x[j, qstart + k] = keys[q] + 128
                y[j, qstart + k] = vals[q] + 80
    elif task == "copy":
        start = seq - 8 if extended else 32
        for j in range(batch):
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
        bits = rng.integers(0, 2, (batch, seq))
        x = bits + 4
        y = (np.cumsum(bits, axis=1) % 16) + 80
    else:
        raise ValueError(task)
    return torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)


@torch.no_grad()
def evaluate_suite(model: ModernGPT, device: str, seq: int = 128, split: str = "test", full: bool = True) -> tuple[dict, float, float]:
    model.eval()
    tests = [
        ("lm", "lm", seq, 24, False),
        ("recall", "recall", seq, 24, False),
        ("copy", "copy", seq, 24, False),
        ("count", "count", seq, 24, False),
    ]
    if full:
        tests += [
            ("lm_2x", "lm", 2 * seq, 24, False),
            ("recall_2x", "recall", 2 * seq, 24, True),
            ("copy_2x", "copy", 2 * seq, 24, True),
            ("recall_4x", "recall", 4 * seq, 24, True),
            ("copy_4x", "copy", 4 * seq, 24, True),
            ("recall_hard", "recall", seq, 48, False),
        ]
    use_amp = device in ("cuda", "mps")
    n_batches = 8 if full else 4
    metrics = {}
    for ti, (name, task, length, pairs, extended) in enumerate(tests):
        loss_sum, corr, tot = 0.0, 0, 0
        bsz = 32 if length <= 256 else 16
        for j in range(n_batches):
            x, y = make_batch(task, split, 90000000 + ti * 10000 + j, bsz, length, device, pairs=pairs, extended=extended)
            with torch.autocast(device_type=device if use_amp else "cpu", dtype=torch.bfloat16, enabled=use_amp):
                logits = model.forward_logits(x)
            loss_sum += F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1), ignore_index=-100, reduction="sum").item()
            mask = y != -100
            corr += ((logits.argmax(-1) == y) & mask).sum().item()
            tot += mask.sum().item()
        metrics[name + "_loss"] = loss_sum / tot
        metrics[name + "_accuracy"] = corr / tot

    comp4 = (metrics["lm_loss"] / math.log(256) + sum(metrics[t + "_loss"] / math.log(16) for t in ("recall", "copy", "count"))) / 4.0
    comp_all = sum(metrics[name + "_loss"] / math.log(256 if task == "lm" else 16) for name, task, *_ in tests) / len(tests)
    model.train()
    return metrics, comp4, comp_all


def train_one(variant: str, seed: int, steps: int, lr: float, device: str, dim: int = 192, n_layers: int = 6, n_heads: int = 4, base_mlp: int = 512) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    seq = 128
    batch = 32
    model = ModernGPT(variant=variant, vocab_size=256, dim=dim, n_layers=n_layers, n_heads=n_heads, base_mlp_hidden=base_mlp).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = max(20, int(0.05 * steps))
    use_amp = device in ("cuda", "mps")

    t0 = time.monotonic()
    curve = []
    model.train()
    for step in range(steps):
        if step < warmup:
            cur_lr = lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        x, y = make_batch(TASKS[step % 4], "train", 2000000 + seed * 100000 + step, batch, seq, device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device if use_amp else "cpu", dtype=torch.bfloat16, enabled=use_amp):
            loss = model(x, y)
        if not torch.isfinite(loss):
            return dict(variant=variant, seed=seed, status="failed", error=f"nonfinite at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % 200 == 0 or step == steps - 1:
            vm, c4, _ = evaluate_suite(model, device, seq=seq, split="val", full=False)
            curve.append({
                "step": step + 1,
                "tokens": (step + 1) * batch * seq,
                "comp4": c4,
                "lm_loss": vm["lm_loss"],
                "recall_acc": vm["recall_accuracy"],
                "copy_acc": vm["copy_accuracy"],
                "count_acc": vm["count_accuracy"],
                "elapsed": time.monotonic() - t0,
            })

    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
    train_sec = time.monotonic() - t0

    metrics, comp4, comp_all = evaluate_suite(model, device, seq=seq, split="test", full=True)
    rec = dict(
        variant=variant,
        seed=seed,
        status="ok",
        params=model.nparams,
        mlp_hidden=model.mlp_hidden,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        lr=lr,
        steps=steps,
        train_tokens=steps * batch * seq,
        train_seconds=train_sec,
        tok_per_sec=(steps * batch * seq) / max(1e-6, train_sec),
        comp4=comp4,
        comp_all=comp_all,
        metrics=metrics,
        curve=curve,
        device=device,
    )
    print(
        f"[{variant:14s} s{seed}] params={model.nparams/1e6:.2f}M comp4={comp4:.4f} comp10={comp_all:.4f} "
        f"lm={metrics['lm_loss']:.3f} rec={metrics['recall_accuracy']*100:5.1f}% "
        f"copy={metrics['copy_accuracy']*100:5.1f}% cnt={metrics['count_accuracy']*100:5.1f}% "
        f"r2x={metrics['recall_2x_accuracy']*100:5.1f}% r4x={metrics['recall_4x_accuracy']*100:5.1f}% "
        f"hard={metrics['recall_hard_accuracy']*100:5.1f}% ({train_sec:.1f}s)",
        flush=True,
    )
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["standard", "ncka_exact", "cka_linear", "cka_dw", "shift_diagmem", "ncka_diagmem"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[404, 505, 606])
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--out", default=str(ROOT / "results" / "expansion_modern_multitask.json"))
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out_path.read_text()) if out_path.exists() else []
    done_keys = {(r["variant"], r["seed"]) for r in results if r.get("status") == "ok"}

    for seed in args.seeds:
        for var in args.variants:
            if (var, seed) in done_keys:
                print(f"SKIP {var} s{seed} (cached)", flush=True)
                continue
            r = train_one(var, seed, args.steps, args.lr, args.device)
            results.append(r)
            out_path.write_text(json.dumps(results, indent=2))

    print("\n=== EXPANSION 1 SUMMARY: MODERN 6L RoPE+SwiGLU MULTI-TASK + LENGTH EXTRAPOLATION ===")
    by_v = {}
    for r in results:
        if r.get("status") == "ok":
            by_v.setdefault(r["variant"], []).append(r)
    for v, rs in sorted(by_v.items(), key=lambda kv: np.mean([x["comp4"] for x in kv[1]])):
        c4 = [x["comp4"] for x in rs]
        c10 = [x["comp_all"] for x in rs]
        lm = [x["metrics"]["lm_loss"] for x in rs]
        rec = [x["metrics"]["recall_accuracy"] * 100 for x in rs]
        cpy = [x["metrics"]["copy_accuracy"] * 100 for x in rs]
        cnt = [x["metrics"]["count_accuracy"] * 100 for x in rs]
        r2 = [x["metrics"]["recall_2x_accuracy"] * 100 for x in rs]
        r4 = [x["metrics"]["recall_4x_accuracy"] * 100 for x in rs]
        hr = [x["metrics"]["recall_hard_accuracy"] * 100 for x in rs]
        sd = np.std(c4, ddof=1) if len(c4) > 1 else 0.0
        print(
            f"  {v:14s} n={len(rs)} params={rs[0]['params']/1e6:.2f}M comp4={np.mean(c4):.4f}±{sd:.4f} "
            f"comp10={np.mean(c10):.4f} lm={np.mean(lm):.3f} "
            f"rec={np.mean(rec):5.1f}% copy={np.mean(cpy):5.1f}% cnt={np.mean(cnt):5.1f}% "
            f"r2x={np.mean(r2):5.1f}% r4x={np.mean(r4):5.1f}% hard={np.mean(hr):5.1f}%"
        )


if __name__ == "__main__":
    main()
