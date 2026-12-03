"""Detached, volume-persisted Expansion B: Modern 12-Layer ~64M GPT on Real FineWeb-10B BPE Tokens.

Drops the LLM-discovered layers from the 48-try search into a modern Pre-LN Transformer
(RMSNorm + RoPE + SwiGLU + PyTorch FlashAttention/SDPA, bf16 + torch.compile) at STRICTLY MATCHED
PARAMETERS (~64.2M total, 12 layers, d=512, 8 heads, seq=1024, 500M real FineWeb BPE tokens).

Results are written atomically to Modal Volume `llm-layer-discovery-out:/modern_gpt/<variant>__s<seed>.json`.

Run (detached):
  modal run --detach experiments/expand_modern_gpt.py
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
)
fw_bpe_vol = modal.Volume.from_name("lsq-opt-data")
out_vol = modal.Volume.from_name("llm-layer-discovery-out", create_if_missing=True)
app = modal.App("llm-layer-discovery-modern-gpt")


def _load_shard(path: Path):
    import torch
    header = torch.from_file(str(path), False, 256, dtype=torch.int32)
    assert header[0] == 20240520 and header[1] == 1, f"unexpected shard header {header[:4]}"
    n = int(header[2])
    t = torch.empty(n, dtype=torch.uint16)
    with open(path, "rb", buffering=0) as fh:
        fh.seek(1024)
        assert fh.readinto(t.numpy()) == 2 * n
    return t


@app.function(
    image=image,
    gpu="H100",
    volumes={"/data": fw_bpe_vol, "/out": out_vol},
    timeout=3600,
    retries=0,
    max_containers=6,
)
def train_variant(job: dict) -> str:
    import sys
    import torch

    sys.path.insert(0, "/root/repo")
    from src.modern_gpt import ModernGPT, eval_zero_shot_incontext

    variant = job["variant"]
    seed = job["seed"]
    out_dir = Path("/out/modern_gpt")
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{variant}__s{seed}.json"
    if dst.exists():
        print(f"SKIP {dst.name} (already exists)", flush=True)
        return dst.name

    torch.set_float32_matmul_precision("high")
    tokens_budget = job["tokens"]
    lr = job["lr"]
    seq = 1024
    mb = 32
    acc = 4  # 131,072 tokens / step
    step_tokens = mb * acc * seq
    steps = tokens_budget // step_tokens
    warmup = max(20, int(0.04 * steps))

    torch.manual_seed(seed)
    np.random.seed(seed)

    shard_dir = Path("/data/fineweb10B")
    train_shards = sorted(shard_dir.glob("fineweb_train_*.bin"))[:6]
    train_data = torch.cat([_load_shard(f) for f in train_shards])
    val_data = _load_shard(shard_dir / "fineweb_val_000000.bin")

    raw_model = ModernGPT(
        variant=variant,
        vocab_size=50304,
        dim=512,
        n_layers=12,
        n_heads=8,
        base_mlp_hidden=1408,
    ).cuda()
    nparams = raw_model.nparams
    non_emb = raw_model.non_emb_params
    mlp_hidden = raw_model.mlp_hidden

    decay = [p for p in raw_model.parameters() if p.dim() >= 2]
    nodecay = [p for p in raw_model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
        fused=True,
    )
    model = torch.compile(raw_model)

    def get_batch(src: torch.Tensor, step_idx: int, micro_idx: int, slen: int, bsz: int):
        stride = bsz * slen
        offset = ((step_idx * acc + micro_idx) * stride + seed * 1_000_003) % (len(src) - stride - 1)
        chunk = src[offset : offset + stride + 1].to(torch.int64)
        x = chunk[:-1].view(bsz, slen).cuda(non_blocking=True)
        y = chunk[1:].view(bsz, slen).cuda(non_blocking=True)
        return x, y

    @torch.no_grad()
    def eval_val(slen: int = 1024, n_batches: int = 40) -> float:
        raw_model.eval()
        bsz = 16 if slen == 1024 else 8
        losses = []
        for j in range(n_batches):
            off = j * bsz * slen
            chunk = val_data[off : off + bsz * slen + 1].to(torch.int64)
            x = chunk[:-1].view(bsz, slen).cuda(non_blocking=True)
            y = chunk[1:].view(bsz, slen).cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = raw_model(x, y)
            losses.append(float(loss.item()))
        raw_model.train()
        return float(np.mean(losses))

    print(
        f"[{variant} s{seed}] params={nparams:,} (non_emb={non_emb:,}, mlp={mlp_hidden}) "
        f"steps={steps} ({steps*step_tokens/1e6:.1f}M tok) lr={lr}",
        flush=True,
    )

    curve = []
    t_total_start = time.monotonic()
    t_steady_start = None
    steady_tokens = 0

    model.train()
    for step in range(steps):
        if step == 5:
            torch.cuda.synchronize()
            t_steady_start = time.monotonic()
            steady_tokens = 0
        if step < warmup:
            cur_lr = lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        tr_loss = 0.0
        for mi in range(acc):
            x, y = get_batch(train_data, step, mi, seq, mb)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, y) / acc
            if not torch.isfinite(loss):
                rec = dict(variant=variant, seed=seed, status="failed", error=f"nonfinite at step {step}")
                dst.write_text(json.dumps(rec))
                out_vol.commit()
                return dst.name
            loss.backward()
            tr_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        if t_steady_start is not None:
            steady_tokens += step_tokens

        if (step + 1) % 250 == 0 or step == steps - 1:
            vl = eval_val(1024, n_batches=32)
            elapsed = time.monotonic() - t_total_start
            tok_s = steady_tokens / max(1e-6, time.monotonic() - t_steady_start) if t_steady_start else 0.0
            pt = {
                "step": step + 1,
                "tokens": (step + 1) * step_tokens,
                "train_loss": tr_loss,
                "val_loss": vl,
                "val_ppl": math.exp(min(20.0, vl)),
                "elapsed": elapsed,
            }
            curve.append(pt)
            print(
                f"[{variant:14s} s{seed}] step {step+1:4d}/{steps} ({pt['tokens']/1e6:5.1f}M tok) "
                f"val={vl:.4f} (ppl={pt['val_ppl']:.2f}) {tok_s/1e3:.1f}k tok/s",
                flush=True,
            )

    torch.cuda.synchronize()
    total_sec = time.monotonic() - t_total_start
    steady_tok_s = steady_tokens / max(1e-6, time.monotonic() - t_steady_start) if t_steady_start else 0.0

    final_val_1024 = eval_val(1024, n_batches=128)
    final_val_2048 = eval_val(2048, n_batches=64)
    zs = eval_zero_shot_incontext(raw_model, device="cuda", seed=2026)

    rec = dict(
        variant=variant, seed=seed, status="ok",
        params=nparams, non_emb_params=non_emb, mlp_hidden=mlp_hidden,
        dim=512, n_layers=12, n_heads=8, lr=lr,
        tokens=steps * step_tokens, steps=steps,
        total_seconds=total_sec, steady_tok_per_sec=steady_tok_s,
        final_val_loss_1024=final_val_1024, final_val_ppl_1024=math.exp(final_val_1024),
        final_val_loss_2048=final_val_2048, final_val_ppl_2048=math.exp(final_val_2048),
        zero_shot=zs, curve=curve, device=torch.cuda.get_device_name(),
    )
    dst.write_text(json.dumps(rec))
    out_vol.commit()
    print(
        f"DONE {variant:14s} s{seed}: val1024={final_val_1024:.4f} (ppl={math.exp(final_val_1024):.2f}) "
        f"val2048={final_val_2048:.4f} ind_acc={zs['zs_induction_acc']*100:.1f}% "
        f"mqar16={zs['zs_mqar_16p_acc']*100:.1f}% mqar32={zs['zs_mqar_32p_acc']*100:.1f}% "
        f"tok/s={steady_tok_s/1e3:.1f}k ({total_sec:.1f}s)",
        flush=True,
    )
    return dst.name


@app.local_entrypoint()
def main(tokens: int = 500_000_000, lr: float = 1.5e-3, seed: int = 0, variants: str = ""):
    all_variants = ["standard", "ncka_exact", "cka_linear", "cka_dw", "shift_diagmem", "ncka_diagmem"]
    chosen = [v.strip() for v in variants.split(",") if v.strip()] if variants else all_variants
    jobs = [dict(variant=v, seed=seed, tokens=tokens, lr=lr) for v in chosen]
    handles = [train_variant.spawn(j) for j in jobs]
    meta_path = ROOT / "results" / f"modern_gpt_s{seed}_calls.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps({"expected": len(jobs), "call_ids": [h.object_id for h in handles]}, indent=2))
    print(f"Spawned {len(handles)} H100 modern 12L GPT runs ({tokens/1e6:.0f}M tok, seed={seed}). Saved to {meta_path}", flush=True)
