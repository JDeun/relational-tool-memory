"""Independent audit of the 18-path selective write replication."""

from fractions import Fraction

import numpy as np
from rtm_repair_memodaydory_equal_check import _array
from rtm_repair_memodaydory_route_check import _counts, _matches
from rtm_repair_memodaydory_toggle_check import _controls, _finite, _switch

DIRECT = (1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 16, 17)
CANDIDATE = 9


def _validate(raw, yes, conflict, english, expected_order):
    _array(yes, (8, 4, 2), np.bool_, "answers")
    _array(conflict, (8, 4), np.bool_, "conflict")
    _array(english, (8, 4), np.bool_, "language")
    if not np.array_equal(yes[..., 0] ^ yes[..., 1], conflict):
        raise ValueError("Conflict mask disagrees with paired answers")
    shared = _array(raw.get("shared"), (8, 4), np.bool_, "shared")
    numeric = _array(raw.get("numeric"), (8, 4), np.bool_, "numeric")
    signal = _array(raw.get("signal"), (8, 4), np.bool_, "signal")
    if not np.array_equal(shared, numeric & ~signal):
        raise ValueError("Shared values must be numeric and have no signal")
    for kind in (numeric, ~numeric):
        # Four cells per type, ordered by 2 * signal + conflict.
        cells = 2 * signal[kind] + conflict[kind]
        if np.bincount(cells, minlength=4).tolist() != [4, 0, 4, 8]:
            raise ValueError("Invalid conflict and signal counts within question type")

    scores = _finite(raw, "scores", (18, 8, 4, 2))
    mask = signal[..., None]
    _switch(scores[7:11], mask, "scores")
    _controls(scores, mask)
    shift = scores[2] + np.float32(0.4)
    for arm, expected in ((16, shift), (17, np.where(mask, shift, scores[2]))):
        if not np.array_equal(scores[arm].view(np.uint32), expected.view(np.uint32)):
            raise ValueError(f"Incorrect float32 offset for path {arm}")
    token_mask = np.repeat(signal, 2, axis=1)[..., None]
    for name in ("early", "h42", "vectors", "diag"):
        trace = _finite(raw, name, (4, 8, 8, 6 if name == "diag" else 3072))
        _switch(trace, token_mask, name)
    order = _array(raw.get("order"), (8, 18), np.int64, "order")
    if not np.array_equal(order, expected_order) or any(
        sorted(row) != list(range(18)) for row in order.tolist()
    ):
        raise ValueError("Invalid comparison schedule")
    for name in ("ns", "peak", "baseline"):
        if (_array(raw.get(name), (18, 8), np.int64, name) <= 0).any():
            raise ValueError(f"Nonpositive {name}")
    if (raw["baseline"] > raw["peak"]).any():
        raise ValueError("Peak below baseline RSS")


def _resources(raw, hits):
    times = [sorted(row) for row in raw["ns"].tolist()]
    totals = list(map(sum, times))
    peaks = list(map(max, raw["peak"].tolist()))
    extra = list(map(max, (raw["peak"] - raw["baseline"]).tolist()))
    best = min(DIRECT, key=lambda k: (-hits[k], totals[k], k))
    c = CANDIDATE
    cost = False
    if hits[c] and hits[best]:
        ratio = Fraction(totals[c], hits[c]) / Fraction(totals[best], hits[best])
        cost = max(ratio, Fraction(peaks[c], peaks[best])) <= Fraction(21, 20)
    # The linearly interpolated 95th percentile of eight entries is at 6.65.
    return {
        "seconds": [t / 10**9 for t in totals],
        "perCorrect": [
            t / (n * 10**9) if n else None for t, n in zip(totals, hits, strict=True)
        ],
        "medianSeconds": [(t[3] + t[4]) / (2 * 10**9) for t in times],
        "p95Seconds": [(7 * t[6] + 13 * t[7]) / (20 * 10**9) for t in times],
        "minSeconds": [t[0] / 10**9 for t in times],
        "maxSeconds": [t[-1] / 10**9 for t in times],
        "peakMiB": [p / 2**20 for p in peaks],
        "extraMiB": [p / 2**20 for p in extra],
        "bestDirect": best,
        "cost": cost,
    }


def check(raw, yes, conflict, english, expected_order, saved):
    """Match the saved scorecard after validating all independent paths."""
    _validate(raw, yes, conflict, english, expected_order)
    counts = _counts(raw["scores"], yes, conflict, english)
    hits, by = counts["hits"], counts["byType"]
    resources = _resources(raw, hits)
    c = CANDIDATE
    gates = {
        "improved": hits[c] >= hits[7] + 2
        and all(x >= y for x, y in zip(by[c], by[7], strict=True)),
        "moreCorrect": hits[c] > max(hits[0], hits[resources["bestDirect"]]),
        "betterThanPrior": hits[c] > max(hits[6], hits[8]),
        "source": hits[c] > hits[10],
    }
    audited = {
        **counts,
        **resources,
        **gates,
        "superior": resources["cost"] and all(gates.values()),
    }
    for key, expected in audited.items():
        if key not in saved or not _matches(saved[key], expected):
            raise ValueError(f"Incorrect replication field {key}")
    return {**{k: saved[k] for k in audited}, "reproduced": True}
