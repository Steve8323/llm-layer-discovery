"""Parallel CPU replication of the exact 48-try proxy benchmark (`astra_arch`, 100K params, 2 layers).

Replicates all 8 headline architectures across 4 seeds each (seed 0 validation + fresh test seeds
101, 202, 303 = 32 independent runs) using ProcessPoolExecutor on local CPU cores.

Usage:
  python -m experiments.run_proxy_replication
"""
import concurrent.futures
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _worker(job: dict) -> dict:
    import torch
    torch.set_num_threads(1)
    from src.harness import evaluate

    r = evaluate(
        job["proposal"],
        seed=job["seed"],
        budget=100000,
        layers=2,
        steps=1200,
        batch=16,
        seq=64,
        split=job["split"],
        eval_batches=4,
        device="cpu",
        lr=0.003,
    )
    r["key"] = job["key"]
    r["stage"] = job["stage"]
    return r


def main():
    from src.engine import baselines, discovered_programs

    progs = {
        **discovered_programs(),
        "standard_softmax_4h": baselines()["standard_softmax_4h"],
        "softmax_4h": baselines()["softmax_4h"],
    }
    jobs = []
    for key, prop in progs.items():
        jobs.append(dict(stage="proxy_val", key=key, proposal=prop, seed=0, split="val"))
        for seed in (101, 202, 303):
            jobs.append(dict(stage="proxy_fresh", key=key, proposal=prop, seed=seed, split="test"))

    workers = min(6, os.cpu_count() or 4)
    print(f"Running {len(jobs)} exact 100K proxy replications across {workers} CPU workers...", flush=True)
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_worker, jobs):
            results.append(r)
            m = r["metrics"]
            print(
                f"[{r['stage']:11s}] {r['key']:20s} s{r['seed']:3d} comp={r['score']:.4f} "
                f"lm={m.get('lm_loss',0):.3f} rec={m.get('recall_accuracy',0)*100:5.1f}% "
                f"copy={m.get('copy_accuracy',0)*100:5.1f}% cnt={m.get('count_accuracy',0)*100:5.1f}% ({r['seconds']:.1f}s)",
                flush=True,
            )

    out_path = ROOT / "results" / "proxy_replication.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))

    for stage in ("proxy_val", "proxy_fresh"):
        print(f"\n=== LOCAL REPLICATION SUMMARY: {stage} ===")
        by_k = {}
        for r in results:
            if r["stage"] == stage:
                by_k.setdefault(r["key"], []).append(r)
        for k, rs in sorted(by_k.items(), key=lambda kv: np.mean([x["score"] for x in kv[1]])):
            sc = [x["score"] for x in rs]
            lm = [x["metrics"]["lm_loss"] for x in rs]
            rec = [x["metrics"]["recall_accuracy"] * 100 for x in rs]
            cpy = [x["metrics"]["copy_accuracy"] * 100 for x in rs]
            cnt = [x["metrics"]["count_accuracy"] * 100 for x in rs]
            sd = np.std(sc, ddof=1) if len(sc) > 1 else 0.0
            print(f"  {k:20s} n={len(rs)} comp={np.mean(sc):.4f}±{sd:.4f} lm={np.mean(lm):.3f} rec={np.mean(rec):5.1f}% copy={np.mean(cpy):5.1f}% cnt={np.mean(cnt):5.1f}%")
    print(f"\nSaved {len(results)} records to {out_path}")


if __name__ == "__main__":
    main()
