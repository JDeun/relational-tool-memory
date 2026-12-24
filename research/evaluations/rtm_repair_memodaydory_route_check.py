"""Independent scalar audit of the fourteen-path Dory route comparison."""

from fractions import Fraction
from math import isclose, isfinite
from numbers import Integral, Real

import numpy as np


def _validate(raw, yes, conflict, english, expected_order):
    for mask, shape in ((yes, (8, 4, 2)), (conflict, (8, 4)), (english, (8, 4))):
        if mask.shape != shape or mask.dtype != np.bool_:
            raise ValueError("Invalid binary answer or partition")
    if not np.array_equal(yes[..., 0] != yes[..., 1], conflict):
        raise ValueError("Conflict mask disagrees with the paired answers")
    scores = raw["scores"]
    if (
        scores.shape != (14, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected 14 complete finite FP32 paths")
    order = raw["order"]
    if (
        order.shape != (8, 14)
        or order.dtype != np.int64
        or not np.array_equal(order, expected_order)
        or any(sorted(row) != list(range(14)) for row in order.tolist())
    ):
        raise ValueError("Invalid route schedule")
    for key in ("ns", "peak", "baseline", "lengths"):
        expected = (8, 8) if key == "lengths" else (14, 8)
        x = raw[key]
        if x.shape != expected or x.dtype != np.int64 or (x <= 0).any():
            raise ValueError(f"Invalid {key}")
    if (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Peak below baseline RSS")


def _counts(scores, yes, conflict, english):
    """Use sets of correctly answered cells to form the paired contrasts."""
    cells = list(np.ndindex(8, 4, 2))
    right = [{c for c in cells if bool(row[c] > 0) == bool(yes[c])} for row in scores]
    changing = {c for c in cells if conflict[c[:2]]}
    first_language = {c for c in cells if english[c[:2]]}

    def split(items, first=changing):
        return [len(items & first), len(items - first)]

    return {
        "hits": list(map(len, right)),
        "byType": [split(r) for r in right],
        "language": [split(r, first_language) for r in right],
        "corrected": [split(r - right[0]) for r in right],
        "harmed": [split(right[0] - r) for r in right],
    }


def _replay(raw, yes, conflict, english):
    counts = _counts(raw["scores"], yes, conflict, english)
    hits, by = counts["hits"], counts["byType"]
    times = [sorted(row) for row in raw["ns"].tolist()]
    total = list(map(sum, times))
    peaks = list(map(max, raw["peak"].tolist()))
    extras = [
        max(p - b for p, b in zip(peak, start, strict=True))
        for peak, start in zip(
            raw["peak"].tolist(), raw["baseline"].tolist(), strict=True
        )
    ]
    direct = min((1, 2, 3, 5, 12), key=lambda p: (-hits[p], total[p], p))
    cost = False
    if hits[direct] and hits[8]:
        speed = Fraction(total[8], hits[8]) / Fraction(total[direct], hits[direct])
        memory = Fraction(peaks[8], peaks[direct])
        cost = max(speed, memory) <= Fraction(21, 20)
    gates = {
        "improved": hits[8] - hits[13] >= 2
        and all(by[8][k] >= by[13][k] for k in (0, 1)),
        "moreCorrect": hits[8] > hits[0] and hits[8] > hits[direct],
        "betterThanPrior": all(hits[8] > hits[p] for p in (4, 6)),
        "source": all(hits[8] > hits[p] for p in (10, 11)),
        "cost": cost,
    }
    return {
        **counts,
        "seconds": [t / 10**9 for t in total],
        "perCorrect": [
            t / (h * 10**9) if h else None for t, h in zip(total, hits, strict=True)
        ],
        "medianSeconds": [(r[3] + r[4]) / (2 * 10**9) for r in times],
        "p95Seconds": [(7 * r[6] + 13 * r[7]) / (20 * 10**9) for r in times],
        "minSeconds": [r[0] / 10**9 for r in times],
        "maxSeconds": [r[7] / 10**9 for r in times],
        "peakMiB": [p / 2**20 for p in peaks],
        "extraMiB": [p / 2**20 for p in extras],
        "bestDirect": direct,
        **gates,
        "superior": all(gates.values()),
    }


def _matches(actual, expected):
    if isinstance(expected, list):
        return (
            isinstance(actual, (list, tuple))
            and len(actual) == len(expected)
            and all(_matches(a, b) for a, b in zip(actual, expected, strict=True))
        )
    if expected is None:
        return actual is None
    if isinstance(expected, bool):
        return isinstance(actual, (bool, np.bool_)) and bool(actual) == expected
    if isinstance(actual, (bool, np.bool_)):
        return False
    if isinstance(expected, int):
        return isinstance(actual, Integral) and actual == expected
    return (
        isinstance(actual, Real)
        and isfinite(actual)
        and isclose(actual, expected, rel_tol=3e-15, abs_tol=1e-15)
    )


def check(raw, yes, conflict, english, expected_order, saved):
    """Compare primary fields only. The caller verifies route diagnostics."""
    _validate(raw, yes, conflict, english, expected_order)
    audited = _replay(raw, yes, conflict, english)
    for key, expected in audited.items():
        if key not in saved or not _matches(saved[key], expected):
            raise ValueError(f"Incorrect route field {key}")
    return {**{key: saved[key] for key in audited}, "reproduced": True}
