"""Independent scalar audit of the 30-path holdback comparison."""

from fractions import Fraction
from statistics import median, quantiles

import numpy as np
from rtm_repair_memodaydory_route_check import _counts, _matches

DIRECT = (1, 2, 3, 5, 13, 14, 17, 18, 19, 20, 21, 22, 27, 28, 29)
CANDIDATE = 24


def _validate(raw, yes, conflict, english, expected_order):
    for a, shape in ((yes, (8, 4, 2)), (conflict, (8, 4)), (english, (8, 4))):
        if a.shape != shape or a.dtype != np.bool_:
            raise ValueError("Invalid answer or partition")
    if not np.array_equal(yes[..., 0] != yes[..., 1], conflict):
        raise ValueError("Inconsistent conflict mask")
    scores = raw["scores"]
    if (
        scores.shape != (30, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected 30 complete finite FP32 paths")
    order = raw["order"]
    if (
        order.shape != (8, 30)
        or order.dtype != np.int64
        or not np.array_equal(order, expected_order)
        or any(sorted(row) != list(range(30)) for row in order.tolist())
    ):
        raise ValueError("Invalid holdback schedule")
    sizes = ("lengths", "isolatedLengths")
    for key in (*sizes, "ns", "peak", "baseline"):
        shape = (8, 8) if key in sizes else (30, 8)
        x = raw.get(key)
        if (
            not isinstance(x, np.ndarray)
            or x.shape != shape
            or x.dtype != np.int64
            or (x <= 0).any()
        ):
            raise ValueError(f"Invalid {key}")
    if (raw["isolatedLengths"] >= raw["lengths"]).any():
        raise ValueError("Each isolated prompt must be shorter than the full prompt")
    if (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Peak below baseline RSS")


def _resources(raw, hits):
    batches = raw["ns"].tolist()
    total = list(map(sum, batches))
    peaks = list(map(max, raw["peak"].tolist()))
    extras = list(map(max, (raw["peak"] - raw["baseline"]).tolist()))
    best = min(DIRECT, key=lambda j: (-hits[j], total[j], j))
    cost = False
    if hits[CANDIDATE] and hits[best]:
        # Compare unrounded time per correct answer and total peak RSS.
        speed = Fraction(total[CANDIDATE], hits[CANDIDATE]) / Fraction(
            total[best], hits[best]
        )
        rss = Fraction(peaks[CANDIDATE], peaks[best])
        cost = max(speed, rss) <= Fraction(21, 20)
    return {
        "seconds": [t / 10**9 for t in total],
        "perCorrect": [
            t / (n * 10**9) if n else None for t, n in zip(total, hits, strict=True)
        ],
        "medianSeconds": [median(row) / 10**9 for row in batches],
        "p95Seconds": [
            quantiles(row, n=20, method="inclusive")[-1] / 10**9 for row in batches
        ],
        "minSeconds": [min(row) / 10**9 for row in batches],
        "maxSeconds": [max(row) / 10**9 for row in batches],
        "peakMiB": [p / 2**20 for p in peaks],
        "extraMiB": [p / 2**20 for p in extras],
        "bestDirect": best,
        "cost": cost,
    }


def check(raw, yes, conflict, english, expected_order, saved):
    """Reconstruct the scorecard from raw measurements and paired answers."""
    _validate(raw, yes, conflict, english, expected_order)
    counts = _counts(raw["scores"], yes, conflict, english)
    hits, by = counts["hits"], counts["byType"]
    resources = _resources(raw, hits)
    gates = {
        "improved": hits[CANDIDATE] - hits[8] >= 2
        and all(x >= y for x, y in zip(by[CANDIDATE], by[8], strict=True)),
        "moreCorrect": hits[CANDIDATE] > max(hits[0], hits[resources["bestDirect"]]),
        "betterThanPrior": hits[CANDIDATE] > max(hits[4], hits[6], hits[7], hits[10]),
        "source": all(
            hits[CANDIDATE] > hits[p] for p in (9, 11, 12, 15, 16, 23, 25, 26)
        ),
    }
    audited = {
        **counts,
        **resources,
        **gates,
        "superior": resources["cost"] and all(gates.values()),
    }
    for key, value in audited.items():
        if key not in saved or not _matches(saved[key], value):
            raise ValueError(f"Incorrect holdback field {key}")
    return {**{k: saved[k] for k in audited}, "reproduced": True}
