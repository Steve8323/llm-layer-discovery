"""Expansion 2: Modern 6-Layer Pre-LN RoPE + SwiGLU + SDPA GPT on Pure GPT-2 BPE Language Modeling.

Trains strictly parameter-matched 6-layer modern GPT models (~17.6M total / ~4.7M non-embedding,
dim=256, 4 heads, vocab=50304) from scratch on real GPT-2 BPE tokens (interleaved CodeParrot Python
and MetaMathQA — zero epoch repetition), and evaluates:
  - Held-out Python Code BPE validation loss & perplexity (262K tokens, seq=256 & 2x seq=512)
  - Held-out Math Word Problems BPE validation loss & perplexity (262K tokens)
  - Zero-shot In-Context Induction Copy (64+64 random BPE tokens, zero fine-tuning)
  - Zero-shot BPE Multi-Query Associative Recall (16 pairs, zero fine-tuning)
  - Step-by-step val curves for exact tokens-to-target speedup vs Standard RoPE Attention

Usage:
  python -m experiments.expand_modern_bpe_lm --data-dir data/bpe --ood-dir data/ood
"""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from src.modern_gpt import ModernGPT, eval_zero_shot_incontext

ROOT = Path(__file__).resolve().parent.parent


def load_shard(path: Path) -> torch.Tensor:
    header = torch.from_file(str(path), False, 256, dtype=torch.int32)
    assert header[0] == 20240520 and header[1] == 1
    n = int(header[2])
    t = torch.empty(n, dtype=torch.uint16)
    with open(path, "rb", buffering=0) as fh:
        fh.seek(1024)
        assert fh.readinto(t.numpy()) == 2 * n
    return t


def train_bpe(variant: str, seed: int, steps: int, lr: float, device: str, train_code: torch.Tensor, train_math: torch.Tensor, val_code: torch.Tensor, val_math: torch.Tensor, dim: int = 192, base_mlp: int = 512, acc: int = 1) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    seq = 256
    mb = 16
    step_tokens = mb * acc * seq
    warmup = max(20, int(0.05 * steps))
    use_amp = device in ("cuda", "mps")

    model = ModernGPT(variant=variant, vocab_size=50304, dim=dim, n_layers=6, n_heads=4, base_mlp_hidden=base_mlp).to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )

    def get_batch(src: torch.Tensor, idx: int, slen: int, bsz: int):
        stride = bsz * slen
        off = (idx * stride + seed * 100003) % (len(src) - stride - 1)
        chunk = src[off : off + stride + 1].to(torch.int64)
        return chunk[:-1].view(bsz, slen).to(device), chunk[1:].view(bsz, slen).to(device)

    @torch.no_grad()
    def eval_stream(src: torch.Tensor, slen: int = 256, n_batches: int = 32) -> float:
        model.eval()
        bsz = 16 if slen <= 256 else 8
        losses = []
        for j in range(n_batches):
            off = (j * bsz * slen) % (len(src) - bsz * slen - 1)
            chunk = src[off : off + bsz * slen + 1].to(torch.int64)
            x = chunk[:-1].view(bsz, slen).to(device)
            y = chunk[1:].view(bsz, slen).to(device)
            with torch.autocast(device_type=device if use_amp else "cpu", dtype=torch.bfloat16, enabled=use_amp):
                loss = model(x, y)
            losses.append(float(loss.item()))
        model.train()
        return float(np.mean(losses))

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

        opt.zero_grad(set_to_none=True)
        for mi in range(acc):
            src = train_code if (step + mi) % 2 == 0 else train_math
            x, y = get_batch(src, step * acc + mi, seq, mb)
            with torch.autocast(device_type=device if use_amp else "cpu", dtype=torch.bfloat16, enabled=use_amp):
                loss = model(x, y) / acc
            if not torch.isfinite(loss):
                return dict(variant=variant, seed=seed, status="failed", error=f"nonfinite at step {step}")
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % 100 == 0 or step == steps - 1:
            vc = eval_stream(val_code, 256, 20)
            vm = eval_stream(val_math, 256, 20)
            vavg = 0.5 * (vc + vm)
            curve.append({
                "step": step + 1,
                "tokens": (step + 1) * step_tokens,
                "val_code": vc,
                "val_math": vm,
                "val_avg": vavg,
                "elapsed": time.monotonic() - t0,
            })

    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
    train_sec = time.monotonic() - t0

    val_code_256 = eval_stream(val_code, 256, 48)
    val_math_256 = eval_stream(val_math, 256, 48)
    val_code_512 = eval_stream(val_code, 512, 24)
    val_avg_256 = 0.5 * (val_code_256 + val_math_256)
    zs = eval_zero_shot_incontext(model, device=device, seed=2026)

    rec = dict(
        variant=variant,
        seed=seed,
        status="ok",
        params=model.nparams,
        non_emb_params=model.non_emb_params,
        mlp_hidden=model.mlp_hidden,
        dim=dim,
        n_layers=6,
        n_heads=4,
        lr=lr,
        steps=steps,
        tokens=steps * step_tokens,
        train_seconds=train_sec,
        tok_per_sec=(steps * step_tokens) / max(1e-6, train_sec),
        val_code_256=val_code_256,
        val_math_256=val_math_256,
        val_avg_256=val_avg_256,
        val_code_512=val_code_512,
        ppl_avg_256=math.exp(min(20.0, val_avg_256)),
        zero_shot=zs,
        curve=curve,
        device=device,
    )
    print(
        f"[BPE {variant:14s} s{seed}] params={model.nparams/1e6:.2f}M avg={val_avg_256:.4f} (ppl {rec['ppl_avg_256']:.2f}) "
        f"code={val_code_256:.4f} math={val_math_256:.4f} code2x={val_code_512:.4f} "
        f"ind={zs['zs_induction_acc']*100:5.1f}% mqar16={zs['zs_mqar_16p_acc']*100:5.1f}% ({train_sec:.1f}s)",
        flush=True,
    )
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/bpe")
    ap.add_argument("--ood-dir", default="data/ood")
    ap.add_argument("--variants", nargs="+", default=["standard", "ncka_exact", "cka_linear", "cka_dw", "shift_diagmem"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--base-mlp", type=int, default=512)
    ap.add_argument("--acc", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--out", default=str(ROOT / "results" / "expansion_modern_bpe_lm.json"))
    args = ap.parse_args()

    dd = Path(args.data_dir)
    od = Path(args.ood_dir)
    train_code = load_shard(dd / "ft_code_train_000000.bin")
    train_math = load_shard(dd / "ft_math_train_000000.bin")
    val_code = load_shard(od / "python_code.bin")
    val_math = load_shard(od / "math_word_problems.bin")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out_path.read_text()) if out_path.exists() else []
    done_keys = {(r["variant"], r["seed"]) for r in results if r.get("status") == "ok"}

    for seed in args.seeds:
        for var in args.variants:
            if (var, seed) in done_keys:
                print(f"SKIP BPE {var} s{seed} (cached)", flush=True)
                continue
            r = train_bpe(var, seed, args.steps, args.lr, args.device, train_code, train_math, val_code, val_math, dim=args.dim, base_mlp=args.base_mlp, acc=args.acc)
            results.append(r)
            out_path.write_text(json.dumps(results, indent=2))

    print("\n=== EXPANSION 2 SUMMARY: MODERN 6L RoPE+SwiGLU PURE BPE LM ===")
    by_v = {}
    for r in results:
        if r.get("status") == "ok":
            by_v.setdefault(r["variant"], []).append(r)
    for v, rs in sorted(by_v.items(), key=lambda kv: np.mean([x["val_avg_256"] for x in kv[1]])):
        va = [x["val_avg_256"] for x in rs]
        vc = [x["val_code_256"] for x in rs]
        vm = [x["val_math_256"] for x in rs]
        v2 = [x["val_code_512"] for x in rs]
        ind = [x["zero_shot"]["zs_induction_acc"] * 100 for x in rs]
        m16 = [x["zero_shot"]["zs_mqar_16p_acc"] * 100 for x in rs]
        print(
            f"  {v:14s} n={len(rs)} avg={np.mean(va):.4f} code={np.mean(vc):.4f} math={np.mean(vm):.4f} "
            f"code2x={np.mean(v2):.4f} ind={np.mean(ind):5.1f}% mqar16={np.mean(m16):5.1f}%"
        )


if __name__ == "__main__":
    main()
