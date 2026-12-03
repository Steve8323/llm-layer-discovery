"""Detached, volume-persisted Modal GPU replication of the 48-try discovery results:
  1. Proxy benchmark (100K params, 2 layers, 1,200 steps, LR 3e-3):
     seed 0 (val) + fresh test seeds 101, 202, 303 across all 8 headline architectures.
  2. 10M scale replication (10M params, 6 layers, 2,400 steps, properly width-scaled LR 3e-4):
     3 seeds (404, 505, 606) across all 7 architectures — INCLUDING `shift_diagmem` (LLM recursive #3),
     completing the 10M multi-seed replication that was blocked on Nov 15.

Results are written atomically to Modal Volume `llm-layer-discovery-out:/replicate/<id>.json`.

Run (detached, survives laptop sleep / Wi-Fi drops):
  modal run --detach experiments/replicate_modal.py
"""
import json
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "numpy==2.1.3")
    .add_local_dir(str(ROOT / "src"), remote_path="/root/repo/src")
    .add_local_file(str(ROOT / "data" / "input.txt"), remote_path="/root/repo/data/input.txt")
)

out_vol = modal.Volume.from_name("llm-layer-discovery-out", create_if_missing=True)
app = modal.App("llm-layer-discovery-replicate")


@app.function(
    image=image,
    gpu="L40S",
    volumes={"/out": out_vol},
    timeout=1800,
    retries=0,
    max_containers=6,
)
def run_shard(shard_id: int, jobs: list[dict]) -> int:
    import sys
    sys.path.insert(0, "/root/repo")
    from src.harness import evaluate

    out_dir = Path("/out/replicate")
    out_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    for job in jobs:
        fid = f"{job['stage']}__{job['key']}__s{job['seed']}.json"
        dst = out_dir / fid
        if dst.exists():
            done += 1
            continue
        r = evaluate(
            job["proposal"],
            seed=job["seed"],
            budget=job["budget"],
            layers=job["layers"],
            steps=job["steps"],
            batch=job["batch"],
            seq=job["seq"],
            split=job["split"],
            eval_batches=job["eval_batches"],
            device="cuda",
            lr=job["lr"],
        )
        r["key"] = job["key"]
        r["stage"] = job["stage"]
        dst.write_text(json.dumps(r))
        out_vol.commit()
        done += 1
        print(
            f"[shard {shard_id}] [{job['stage']}] {job['key']:20s} s{job['seed']} "
            f"score={r['score']:.4f} lm={r['metrics'].get('lm_loss', 0):.3f} "
            f"rec={r['metrics'].get('recall_accuracy', 0)*100:5.1f}% "
            f"copy={r['metrics'].get('copy_accuracy', 0)*100:5.1f}% "
            f"cnt={r['metrics'].get('count_accuracy', 0)*100:5.1f}% ({r['seconds']:.1f}s)",
            flush=True,
        )
    return done


@app.local_entrypoint()
def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from src.engine import baselines, discovered_programs

    progs = {
        **discovered_programs(),
        "standard_softmax_4h": baselines()["standard_softmax_4h"],
        "softmax_4h": baselines()["softmax_4h"],
    }

    proxy_jobs = []
    for key, prop in progs.items():
        proxy_jobs.append(dict(
            stage="proxy_val", key=key, proposal=prop, seed=0,
            budget=100000, layers=2, steps=1200, batch=16, seq=64,
            split="val", eval_batches=4, lr=0.003,
        ))
        for seed in (101, 202, 303):
            proxy_jobs.append(dict(
                stage="proxy_fresh", key=key, proposal=prop, seed=seed,
                budget=100000, layers=2, steps=1200, batch=16, seq=64,
                split="test", eval_batches=4, lr=0.003,
            ))

    scale_keys = ["ncka", "cka_linear", "shift_diagmem", "prev_key_curr_val", "standard_softmax_4h", "rl_960_top1", "random_960_top1"]
    scale_jobs = []
    for key in scale_keys:
        for seed in (404, 505, 606):
            scale_jobs.append(dict(
                stage="scale_10m_lr3e4", key=key, proposal=progs[key], seed=seed,
                budget=10_000_000, layers=6, steps=2400, batch=16, seq=128,
                split="test", eval_batches=4, lr=0.0003,
            ))

    all_jobs = proxy_jobs + scale_jobs
    n_shards = 6
    shards = [all_jobs[i::n_shards] for i in range(n_shards)]
    handles = [run_shard.spawn(i, sh) for i, sh in enumerate(shards)]
    call_ids = [h.object_id for h in handles]
    meta_path = ROOT / "results" / "replicate_calls.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps({"expected": len(all_jobs), "call_ids": call_ids}, indent=2))
    print(f"Spawned {len(call_ids)} L40S shards ({len(all_jobs)} total runs). Call IDs saved to {meta_path}", flush=True)
