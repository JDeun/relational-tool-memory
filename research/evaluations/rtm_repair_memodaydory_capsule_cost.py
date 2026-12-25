"""Timing and tracked live-storage checks for one precision of the capsule trial."""

import numpy as np

ARMS = (
    "fullBase",
    "fullWrite",
    "base",
    "write",
    "reverse",
    "delete",
    "restore",
    "direct",
)


def _envelope(peak, common):
    """Check all common width assignments, with bit b set for reduced batch b."""
    masks = np.arange(256)[:, None]
    batch = np.arange(8)
    choices = 2 * ((masks >> batch) & 1)
    base = peak[batch, choices].max(axis=1)
    write = peak[batch, choices + 1].max(axis=1)

    # Every assignment pays at least the smaller cost of each batch. Picking
    # that smaller cost independently attains the bound for each family.
    base_bound = int(np.minimum(peak[:, 0], peak[:, 2]).max())
    write_bound = int(np.minimum(peak[:, 1], peak[:, 3]).max())
    if base.min() != base_bound or write.min() != write_bound:
        raise ArithmeticError("Width enumeration and independent peak bounds differ")
    return {
        "masks": len(masks),
        "writeLower": int((write < base).sum()),
        "ties": int((write == base).sum()),
        "writeHigher": int((write > base).sum()),
        "baseMinimumBytes": int(base.min()),
        "writeMinimumBytes": int(write.min()),
        "baseMaxOfMinBytes": base_bound,
        "writeMaxOfMinBytes": write_bound,
        "commonPrefixBytes": common,
        "baseAtPrefixFloor": None if common is None else base_bound == common,
    }


def _arm(times, peak, before, after):
    return {
        "totalNs": [sum(row) for row in times.tolist()],
        "medianNs": np.median(times, axis=1).tolist(),
        "p95Ns": np.percentile(times, 95, axis=1, method="linear").tolist(),
        "beforeBytes": int(before.max()),
        "afterBytes": int(after.max()),
        "peakBytes": int(peak.max()),
    }


def _savings(write, control):
    targets = control["totalNs"]
    saved = [ref - val for ref, val in zip(targets, write["totalNs"], strict=True)]
    size = control["peakBytes"]
    difference = size - write["peakBytes"]
    return {
        "nsSaved": saved,
        "timeSavedFraction": [
            diff / ref for diff, ref in zip(saved, targets, strict=True)
        ],
        "bytesSaved": difference,
        "peakSavedFraction": difference / size if size else None,
    }


def summarize(ns, peak, before, after):
    """Check reduced write against both reduced controls for all three repeats.

    ns axes are repeat, batch, arm. Each storage measurement is [batch, arm].
    The width envelope is descriptive and never changes the registered gate.
    """
    for key, value, shape in (
        ("ns", ns, (3, 8, 8)),
        ("peak", peak, (8, 8)),
        ("before", before, (8, 8)),
        ("after", after, (8, 8)),
    ):
        if (
            not isinstance(value, np.ndarray)
            or value.dtype != np.int64
            or value.shape != shape
            or (value < (1 if key == "ns" else 0)).any()
        ):
            raise ValueError(f"Invalid {key} measurement")
    if not np.array_equal(peak, np.maximum(before, after)):
        raise ValueError("Expected the larger of both storage spans in every cell")

    arms = {
        name: _arm(ns[:, :, i], peak[:, i], before[:, i], after[:, i])
        for i, name in enumerate(ARMS)
    }
    comparisons = {
        name: _savings(arms["write"], arms[name])
        for name in ("fullBase", "base", "direct")
    }
    controls = [comparisons[k] for k in ("base", "direct")]
    time_pass = all(min(c["nsSaved"]) > 0 for c in controls)
    peak_pass = all(c["bytesSaved"] > 0 for c in controls)
    mismatches = np.flatnonzero((before != before[:, :1]).any(axis=1)).tolist()
    common = None if mismatches else int(before.max())
    return {
        "passed": time_pass and peak_pass,
        "time": time_pass,
        "peak": peak_pass,
        "arms": arms,
        "writeVs": comparisons,
        "preForkIdentical": not mismatches,
        "preForkMismatchBatches": mismatches,
        "envelope": _envelope(peak, common),
    }
