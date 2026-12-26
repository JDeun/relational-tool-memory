"""R7987. Collapse histories indistinguishable to a three-action selector."""

import numpy as np
import rtm_repair_memogatehold_data as src

io, PINS = src.io, src.PINS
REG = "d260674bda06e7950f2b6673f4c120ee56e2ed04"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memogatebound-{label}.json"


DEST = file(7987, "policy")


def partition(runs):
    if runs.ndim != 3 or runs.shape[1:] != (3, 3):
        raise ValueError("Expected two records and one target")
    differs = runs[:, :2, 1] != runs[:, :2, 2]
    h, b = np.indices((2, 2), dtype=np.int8)
    old = differs[..., None, None]
    return 2 * old * h + old[:, ::-1] * b


def report():
    d = io.load(src.DEST, PINS[7981])
    bucket = partition(d["runs"])
    # Binary indices that produce the same value share the first index.
    counts = bucket.max((2, 3))
    if bucket.shape != (64, 2, 2, 2) or not np.all(
        np.bincount(counts.ravel(), minlength=4) == [0, 32, 32, 64]
    ):
        raise ValueError("Unexpected return collisions")
    return {
        "run": 7987,
        "registration": REG,
        "sources": [PINS[7981]],
        "layout": "Tool, order, old version, recent version. Minimum two-bit index with the same observable pair. The target is excluded.",
    }, {"bucket": bucket}


if __name__ == "__main__":
    io.save(DEST, *report())
