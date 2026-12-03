"""Wait for detached Modal calls and sync all persisted JSON results from `llm-layer-discovery-out`.

Usage:
  python -m experiments.sync_results --wait   # wait for all spawned call_ids, then sync & summarize
  python -m experiments.sync_results          # sync whatever is currently finished on the volume
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import modal

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def sync_volume() -> dict[str, list[dict]]:
    vol = modal.Volume.from_name("llm-layer-discovery-out")
    out = {"replicate": [], "multitask_l8": [], "modern_gpt": []}
    for folder in out:
        try:
            entries = vol.listdir(f"/{folder}")
        except Exception:
            continue
        for ent in entries:
            if not ent.path.endswith(".json"):
                continue
            raw = b"".join(vol.read_file(ent.path))
            out[folder].append(json.loads(raw.decode("utf-8")))
    RES.mkdir(parents=True, exist_ok=True)
    if out["replicate"]:
        (RES / "modal_replication.json").write_text(json.dumps(out["replicate"], indent=2))
    if out["multitask_l8"]:
        (RES / "expansion_multitask_l8.json").write_text(json.dumps(out["multitask_l8"], indent=2))
    if out["modern_gpt"]:
        (RES / "expansion_modern_gpt.json").write_text(json.dumps(out["modern_gpt"], indent=2))
    return out


def wait_for_calls():
    call_files = sorted(RES.glob("*_calls.json"))
    all_ids = []
    for cf in call_files:
        data = json.loads(cf.read_text())
        all_ids.extend((cf.stem, cid) for cid in data.get("call_ids", []))
    print(f"Waiting on {len(all_ids)} detached Modal function calls...", flush=True)
    pending = list(all_ids)
    t0 = time.monotonic()
    while pending:
        still = []
        for tag, cid in pending:
            fc = modal.FunctionCall.from_id(cid)
            try:
                res = fc.get(timeout=0.5)
                print(f"  [DONE {time.monotonic()-t0:5.0f}s] {tag} {cid} -> {res}", flush=True)
            except TimeoutError:
                still.append((tag, cid))
            except Exception as e:
                print(f"  [ERR  {time.monotonic()-t0:5.0f}s] {tag} {cid} -> {e!r}", flush=True)
        pending = still
        if pending:
            time.sleep(15)


def print_summary(out: dict[str, list[dict]]):
    print(f"\nSynced counts: replicate={len(out['replicate'])}, multitask_l8={len(out['multitask_l8'])}, modern_gpt={len(out['modern_gpt'])}")
    if out["replicate"]:
        for stage in ("proxy_val", "proxy_fresh", "scale_10m_lr3e4"):
            by_k = {}
            for r in out["replicate"]:
                if r.get("stage") == stage and r.get("status") == "ok":
                    by_k.setdefault(r["key"], []).append(r)
            if not by_k:
                continue
            print(f"\n=== REPLICATION: {stage} ===")
            for k, rs in sorted(by_k.items(), key=lambda kv: np.mean([x["score"] for x in kv[1]])):
                sc = [x["score"] for x in rs]
                lm = [x["metrics"]["lm_loss"] for x in rs]
                rec = [x["metrics"]["recall_accuracy"] * 100 for x in rs]
                cpy = [x["metrics"]["copy_accuracy"] * 100 for x in rs]
                cnt = [x["metrics"]["count_accuracy"] * 100 for x in rs]
                sd = np.std(sc, ddof=1) if len(sc) > 1 else 0.0
                print(f"  {k:22s} n={len(rs)} comp={np.mean(sc):.4f}±{sd:.4f} lm={np.mean(lm):.3f} rec={np.mean(rec):5.1f}% copy={np.mean(cpy):5.1f}% cnt={np.mean(cnt):5.1f}%")

    if out["multitask_l8"]:
        print("\n=== EXPANSION A: 8-LAYER 10M FINEWEB-EDU MULTI-TASK ===")
        by_k = {}
        for r in out["multitask_l8"]:
            if r.get("status") == "ok":
                by_k.setdefault(r["key"], []).append(r)
        for k, rs in sorted(by_k.items(), key=lambda kv: np.mean([x["comp4"] for x in kv[1]])):
            c4 = [x["comp4"] for x in rs]
            c10 = [x["comp10"] for x in rs]
            lm = [x["metrics"]["lm_loss"] for x in rs]
            sh = [x["metrics"]["shakespeare_loss"] for x in rs]
            rec = [x["metrics"]["recall_accuracy"] * 100 for x in rs]
            cpy = [x["metrics"]["copy_accuracy"] * 100 for x in rs]
            cnt = [x["metrics"]["count_accuracy"] * 100 for x in rs]
            r2 = [x["metrics"]["recall_2x_accuracy"] * 100 for x in rs]
            c2 = [x["metrics"]["copy_2x_accuracy"] * 100 for x in rs]
            print(f"  {k:22s} n={len(rs)} c4={np.mean(c4):.4f} c10={np.mean(c10):.4f} FW={np.mean(lm):.4f} Sh={np.mean(sh):.4f} rec={np.mean(rec):5.1f}% copy={np.mean(cpy):5.1f}% cnt={np.mean(cnt):5.1f}% r2x={np.mean(r2):5.1f}% c2x={np.mean(c2):5.1f}%")

    if out["modern_gpt"]:
        print("\n=== EXPANSION B: 12-LAYER ~64M MODERN GPT ON FINEWEB-10B BPE ===")
        for r in sorted(out["modern_gpt"], key=lambda x: x.get("final_val_loss_1024", 99.0)):
            if r.get("status") != "ok":
                print(f"  {r.get('variant'):16s} s{r.get('seed')} FAILED: {r.get('error')}")
                continue
            zs = r["zero_shot"]
            print(
                f"  {r['variant']:16s} s{r['seed']} params={r['params']/1e6:5.2f}M "
                f"val1024={r['final_val_loss_1024']:.4f} (ppl {r['final_val_ppl_1024']:5.2f}) "
                f"val2048={r['final_val_loss_2048']:.4f} "
                f"ind={zs['zs_induction_acc']*100:5.1f}% "
                f"mqar16={zs['zs_mqar_16p_acc']*100:5.1f}% mqar32={zs['zs_mqar_32p_acc']*100:5.1f}% "
                f"tok/s={r['steady_tok_per_sec']/1e3:5.1f}k ({r['total_seconds']:.0f}s)"
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", action="store_true")
    args = ap.parse_args()
    if args.wait:
        wait_for_calls()
    out = sync_volume()
    print_summary(out)


if __name__ == "__main__":
    main()
