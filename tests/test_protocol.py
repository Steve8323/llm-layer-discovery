"""Protocol integrity tests: contiguous disjoint splits, corpus SHA-256, and task target masks."""
import hashlib
from src.harness import DATA_PATH, _get_splits, make_batch, TASKS

EXPECTED_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


def test_corpus_hash_and_disjoint_splits():
    raw = DATA_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED_SHA256
    splits = _get_splits()
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == len(raw)
    assert splits["train"] + splits["val"] + splits["test"] == raw


def test_task_batches_and_scoring_masks():
    for task in TASKS:
        x, y = make_batch(task, "val", seed=42, batch=4, seq=64, device="cpu")
        assert x.shape == (4, 64)
        assert y.shape == (4, 64)
        scored = (y != -100).sum().item()
        assert scored > 0
        if task in ("recall", "copy"):
            assert scored == 4 * 8
        elif task == "count":
            assert scored == 4 * 64
