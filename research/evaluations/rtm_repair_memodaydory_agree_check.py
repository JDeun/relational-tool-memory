"""Independent scalar replay of the twenty-path agreement scorecard."""

from fractions import Fraction
from statistics import median, quantiles

import numpy as np
from rtm_repair_memodaydory_route_check import _counts, _matches

DIRECT = (1, 2, 3, 5, 13, 14, 15, 17, 18, 19)


def _validate(raw, yes, conflict, english, expected_order):
    for mask, shape in ((yes, (8, 4, 2)), (conflict, (8, 4)), (english, (8, 4))):
        if mask.shape != shape or mask.dtype != np.bool_:
            raise ValueError("Invalid answer or partition mask")
    if not np.array_equal(yes[..., 0] != yes[..., 1], conflict):
        raise ValueError("Conflict mask disagrees with the paired answers")
    scores = raw["scores"]
    if (
        scores.shape != (20, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected twenty complete finite FP32 paths")
    order = raw["order"]
    if (
        order.shape != (8, 20)
        or order.dtype != np.int64
        or not np.array_equal(order, expected_order)
        or any(sorted(row) != list(range(20)) for row in order.tolist())
    ):
        raise ValueError("Invalid agreement schedule")
    for key in ("ns", "peak", "baseline", "lengths"):
        shape = (8, 8) if key == "lengths" else (20, 8)
        a = raw[key]
        if a.shape != shape or a.dtype != np.int64 or (a <= 0).any():
            raise ValueError(f"Invalid {key}")
    if (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Peak below baseline RSS")


def _resources(raw, hits):
    batches = raw["ns"].tolist()
    total = list(map(sum, batches))
    peak = list(map(max, raw["peak"].tolist()))
    extra = list(map(max, (raw["peak"] - raw["baseline"]).tolist()))
    best = min(DIRECT, key=lambda i: (-hits[i], total[i], i))
    cost = False
    if hits[8] and hits[best]:
        # Keep both 5% comparisons exact even at the last nanosecond or byte.
        time_ratio = Fraction(total[8] * hits[best], total[best] * hits[8])
        cost = max(time_ratio, Fraction(peak[8], peak[best])) <= Fraction(21, 20)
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
        "peakMiB": [p / 2**20 for p in peak],
        "extraMiB": [p / 2**20 for p in extra],
        "bestDirect": best,
        "cost": cost,
    }


def check(raw, yes, conflict, english, expected_order, saved):
    """Verify all registered fields, keeping the two hybrids out of DIRECT."""
    _validate(raw, yes, conflict, english, expected_order)
    counts = _counts(raw["scores"], yes, conflict, english)
    hits, by = counts["hits"], counts["byType"]
    resources = _resources(raw, hits)
    gates = {
        "improved": hits[8] >= hits[7] + 2
        and all(x >= y for x, y in zip(by[8], by[7], strict=True)),
        "moreCorrect": hits[8] > max(hits[0], hits[resources["bestDirect"]]),
        "betterThanPrior": hits[8] > max(hits[4], hits[6]),
        "source": all(hits[8] > hits[p] for p in (9, 10, 11, 12, 16)),
    }
    audited = {
        **counts,
        **resources,
        **gates,
        "superior": resources["cost"] and all(gates.values()),
    }
    for key, value in audited.items():
        if key not in saved or not _matches(saved[key], value):
            raise ValueError(f"Incorrect agreement field {key}")
    return {**{key: saved[key] for key in audited}, "reproduced": True}
