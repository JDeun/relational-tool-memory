"""Independent scalar replay of the sixteen-path contrast scorecard."""

from fractions import Fraction

import numpy as np
from rtm_repair_memodaydory_route_check import _counts, _matches

DIRECT = (1, 2, 3, 5, 12, 13, 14, 15)


def _validate(raw, yes, conflict, english, expected_order):
    for mask, shape in ((yes, (8, 4, 2)), (conflict, (8, 4)), (english, (8, 4))):
        if mask.shape != shape or mask.dtype != np.bool_:
            raise ValueError("Invalid answer or partition mask")
    if not np.array_equal(yes[..., 0] != yes[..., 1], conflict):
        raise ValueError("Conflict mask disagrees with the paired answers")
    scores = raw["scores"]
    if (
        scores.shape != (16, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected sixteen complete finite FP32 paths")
    order = raw["order"]
    if (
        order.shape != (8, 16)
        or order.dtype != np.int64
        or not np.array_equal(order, expected_order)
        or any(sorted(row) != list(range(16)) for row in order.tolist())
    ):
        raise ValueError("Invalid contrast schedule")
    for key in ("ns", "peak", "baseline", "lengths"):
        shape = (8, 8) if key == "lengths" else (16, 8)
        a = raw[key]
        if a.shape != shape or a.dtype != np.int64 or (a <= 0).any():
            raise ValueError(f"Invalid {key}")
    if (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Peak below baseline RSS")


def _resources(raw, hits):
    # Compute all gates before converting the integer observations to seconds.
    times = [sorted(row) for row in raw["ns"].tolist()]
    total = list(map(sum, times))
    peaks = list(map(max, raw["peak"].tolist()))
    extras = [
        max(p - b for p, b in zip(peak, baseline, strict=True))
        for peak, baseline in zip(
            raw["peak"].tolist(), raw["baseline"].tolist(), strict=True
        )
    ]
    direct = min(DIRECT, key=lambda j: (-hits[j], total[j], j))
    cost = False
    if hits[8] and hits[direct]:
        time_ratio = Fraction(total[8], hits[8]) / Fraction(total[direct], hits[direct])
        rss_ratio = Fraction(peaks[8], peaks[direct])
        cost = max(time_ratio, rss_ratio) <= Fraction(21, 20)
    return {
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
        "cost": cost,
    }


def check(raw, yes, conflict, english, expected_order, saved):
    """Verify counts, memory, timing and all gates independently of the scorer."""
    _validate(raw, yes, conflict, english, expected_order)
    counts = _counts(raw["scores"], yes, conflict, english)
    hits, by = counts["hits"], counts["byType"]
    resources = _resources(raw, hits)
    gates = {
        "improved": hits[8] - hits[7] >= 2
        and all(by[8][i] >= by[7][i] for i in (0, 1)),
        "moreCorrect": all(hits[8] > hits[p] for p in (0, resources["bestDirect"])),
        "betterThanPrior": all(hits[8] > hits[p] for p in (4, 6)),
        "source": all(hits[8] > hits[p] for p in (10, 11)),
    }
    audited = {
        **counts,
        **resources,
        **gates,
        "superior": resources["cost"] and all(gates.values()),
    }
    for key, value in audited.items():
        if key not in saved or not _matches(saved[key], value):
            raise ValueError(f"Incorrect contrast field {key}")
    return {**{key: saved[key] for key in audited}, "reproduced": True}
