"""One-command local CPU/GPU verification & proxy replication of the 48-try layer discovery results.

Usage:
  python -m experiments.replicate_local --seeds 101 202 303 --steps 1200
  python -m experiments.replicate_local --quick   # fast 200-step smoke check on CPU
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from src.engine import baselines, discovered_programs
from src.harness import evaluate

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--budget", type=int, default=100000)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--quick", action="store_true", help="Fast 200-step 1-seed smoke test")
    ap.add_argument("--out", default=str(ROOT / "results" / "local_replication.json"))
    args = ap.parse_args()

    if args.quick:
        args.seeds = [101]
        args.steps = 200

    progs = {
        **{k: discovered_programs()[k] for k in ["ncka", "cka_linear", "shift_diagmem", "prev_key_curr_val", "rl_960_top1", "random_960_top1"]},
        **{k: baselines()[k] for k in ["standard_softmax_4h", "softmax_4h"]},
    }

    rows = []
    for key, prop in progs.items():
        scores = []
        for seed in args.seeds:
            r = evaluate(
                prop,
                seed=seed,
                budget=args.budget,
                layers=args.layers,
                steps=args.steps,
                seq=args.seq,
                split=args.split,
                eval_batches=4,
                device=args.device,
                lr=args.lr,
            )
            r["key"] = key
            rows.append(r)
            scores.append(r["score"])
            print(
                f"{key:20s} seed={seed} score={r['score']:.4f} "
                f"lm={r['metrics'].get('lm_loss', 0):.3f} "
                f"rec={r['metrics'].get('recall_accuracy', 0)*100:5.1f}% "
                f"copy={r['metrics'].get('copy_accuracy', 0)*100:5.1f}% "
                f"cnt={r['metrics'].get('count_accuracy', 0)*100:5.1f}% "
                f"({r['seconds']:.1f}s)",
                flush=True,
            )
        print(f"  ==> {key:20s} mean={np.mean(scores):.4f} ± {np.std(scores, ddof=1) if len(scores) > 1 else 0.0:.4f}\n", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2))
    print(f"Saved {len(rows)} records to {out_path}")


if __name__ == "__main__":
    main()
