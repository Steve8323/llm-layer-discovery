"""Fixed 4-task benchmark protocol for replicating the 48-try primitive layer search.

Tasks (alternating round-robin):
  1. lm     : TinyShakespeare contiguous 80/10/10 byte-level language modeling
  2. recall : 24-pair / 8-query associative recall (16 possible values)
  3. copy   : Selective copying of 8 marked items out of 32 payloads
  4. count  : Prefix binary counting modulo 16

Composite score (lower is better):
  (lm_ce / ln(256) + recall_ce / ln(16) + copy_ce / ln(16) + count_ce / ln(16)) / 4
"""
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from src.engine import Model

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "input.txt"
TASKS = ["lm", "recall", "copy", "count"]
_SPLITS = None


def _get_splits() -> dict[str, bytes]:
    global _SPLITS
    if _SPLITS is None:
        text = DATA_PATH.read_bytes()
        _SPLITS = {
            "train": text[: int(0.8 * len(text))],
            "val": text[int(0.8 * len(text)) : int(0.9 * len(text))],
            "test": text[int(0.9 * len(text)) :],
        }
    return _SPLITS


def make_batch(task: str, split: str, seed: int, batch: int = 16, seq: int = 64, device: str = "cpu"):
    rng = np.random.default_rng(seed)
    x = np.zeros((batch, seq), dtype=np.int64)
    y = np.full_like(x, -100)
    if task == "lm":
        data = np.frombuffer(_get_splits()[split], dtype=np.uint8)
        ix = rng.integers(0, len(data) - seq - 1, size=batch)
        x = np.stack([data[i : i + seq] for i in ix]).astype(np.int64)
        y = np.stack([data[i + 1 : i + seq + 1] for i in ix]).astype(np.int64)
    elif task == "recall":
        for j in range(batch):
            keys = rng.choice(32, 24, replace=False)
            vals = rng.integers(0, 16, 24)
            x[j, :48:2] = keys + 32
            x[j, 1:48:2] = vals + 80
            for k, q in enumerate(rng.integers(0, 24, 8)):
                x[j, 48 + k] = keys[q] + 128
                y[j, 48 + k] = vals[q] + 80
            x[j, 56:] = 2
    elif task == "copy":
        for j in range(batch):
            vals = rng.integers(0, 16, 32) + 80
            marked = np.sort(rng.choice(32, 8, replace=False))
            x[j, :32] = vals
            x[j, marked] = vals[marked] + 32
            x[j, 32] = 3
            y[j, 32] = vals[marked[0]]
            for k in range(1, 8):
                x[j, 32 + k] = vals[marked[k - 1]]
                y[j, 32 + k] = vals[marked[k]]
            x[j, 40:] = 2
    elif task == "count":
        bits = rng.integers(0, 2, (batch, seq))
        x = bits + 4
        y = (np.cumsum(bits, axis=1) % 16) + 80
    else:
        raise ValueError(task)
    return torch.tensor(x, device=device), torch.tensor(y, device=device)


def evaluate(
    proposal: dict,
    *,
    seed: int = 0,
    budget: int = 100000,
    layers: int = 2,
    steps: int = 1200,
    batch: int = 16,
    seq: int = 64,
    split: str = "val",
    eval_batches: int = 4,
    device: str = "cuda",
    lr: float | None = None,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda":
        assert torch.cuda.is_available()
    start = time.monotonic()
    model = Model(
        proposal["program"],
        heads=proposal.get("heads", 1),
        budget=budget,
        layers=layers,
        vocab=256,
        max_seq=max(256, seq),
    ).to(device)
    actual_lr = lr if lr is not None else (0.003 if budget <= 100000 else 0.001)
    assert actual_lr > 0
    opt = torch.optim.AdamW(model.parameters(), lr=actual_lr, weight_decay=0.01)
    train_seed = 1000000 + seed * 100000
    try:
        model.train()
        for step in range(steps):
            task = TASKS[step % 4]
            x, y = make_batch(task, "train", train_seed + step, batch, seq, device)
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        metrics = {}
        base = 80000000 if split == "val" else 90000000
        with torch.no_grad():
            for ti, task in enumerate(TASKS):
                losses = []
                correct = 0
                total = 0
                for j in range(eval_batches):
                    x, y = make_batch(task, split, base + ti * 1000 + j, batch, seq, device)
                    logits = model(x)
                    losses.append(F.cross_entropy(logits.flatten(0, 1), y.flatten()).item())
                    mask = y != -100
                    correct += ((logits.argmax(-1) == y) & mask).sum().item()
                    total += mask.sum().item()
                metrics[task + "_loss"] = float(np.mean(losses))
                metrics[task + "_accuracy"] = correct / total
        score = (
            metrics["lm_loss"] / math.log(256)
            + sum(metrics[t + "_loss"] / math.log(16) for t in TASKS[1:])
        ) / 4.0
        if not math.isfinite(score) or not all(math.isfinite(v) for v in metrics.values()):
            raise FloatingPointError("nonfinite evaluation metric")
        status = "ok"
        error = None
    except (FloatingPointError, RuntimeError) as exc:
        metrics = {}
        score = 10.0
        status = "failed"
        error = str(exc)[:500]
    if device == "cuda":
        torch.cuda.synchronize()
    out = {
        "learning_rate": actual_lr,
        "proposal": proposal,
        "seed": seed,
        "budget": budget,
        "layers": layers,
        "steps": steps,
        "batch": batch,
        "seq": seq,
        "split": split,
        "params": model.nparams,
        "width": model.width,
        "score": score,
        "metrics": metrics,
        "status": status,
        "error": error,
        "seconds": time.monotonic() - start,
        "train_tokens": steps * batch * seq,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
    }
    del model, opt
    return out
