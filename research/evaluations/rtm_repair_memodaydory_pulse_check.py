"""Post-seal independent replay of the twelve-path pulse scorecard."""

from fractions import Fraction
from math import isclose, isfinite
from numbers import Integral, Real

import numpy as np


def _validate(raw, yes, conflict, english, expected_order):
    for x, shape in ((yes, (8, 4, 2)), (conflict, (8, 4)), (english, (8, 4))):
        if x.shape != shape or x.dtype != np.bool_:
            raise ValueError("Invalid binary answer or partition layout")
    if not np.array_equal(conflict, yes[..., 0] != yes[..., 1]):
        raise ValueError("Conflict mask disagrees with answer pairs")
    scores = raw["scores"]
    if (
        scores.shape != (12, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected complete finite FP32 scores")
    order = raw["order"]
    if (
        order.shape != (8, 12)
        or order.dtype.kind not in "iu"
        or not np.array_equal(order, expected_order)
        or any(sorted(row) != list(range(12)) for row in order.tolist())
    ):
        raise ValueError("Unexpected pulse schedule")
    for key in ("ns", "peak", "baseline", "lengths"):
        x = raw[key]
        shape = (8, 8) if key == "lengths" else (12, 8)
        if x.shape != shape or x.dtype != np.int64 or (x <= 0).any():
            raise ValueError(f"Invalid {key}")
    if (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Peak RSS below starting RSS")


def _counts(scores, yes, conflict, english):
    result = {k: [] for k in ("hits", "byType", "language", "corrected", "harmed")}
    for margins in scores:
        kind, language, fixed, lost = ([0, 0] for _ in range(4))
        for batch, slot, side in np.ndindex(8, 4, 2):
            i = int(not conflict[batch, slot])
            j = int(not english[batch, slot])
            cell = batch, slot, side
            answer = bool(yes[cell])
            before = bool(scores[0][cell] > 0) == answer
            after = bool(margins[cell] > 0) == answer
            kind[i] += after
            language[j] += after
            fixed[i] += after and not before
            lost[i] += before and not after
        result["hits"].append(sum(kind))
        result["byType"].append(kind)
        result["language"].append(language)
        result["corrected"].append(fixed)
        result["harmed"].append(lost)
    return result


def _replay(raw, yes, conflict, english):
    result = _counts(raw["scores"], yes, conflict, english)
    hits, per_type = result["hits"], result["byType"]
    times = [sorted(row) for row in raw["ns"].tolist()]
    total = list(map(sum, times))
    peaks = list(map(max, raw["peak"].tolist()))
    extras = [
        max(int(p) - int(b) for p, b in zip(row, start, strict=True))
        for row, start in zip(raw["peak"], raw["baseline"], strict=True)
    ]
    best = min((1, 2, 3), key=lambda arm: (-hits[arm], total[arm], arm))
    cost = False
    if hits[best] and hits[9]:
        relative_time = Fraction(total[9] * hits[best], total[best] * hits[9])
        cost = max(relative_time, Fraction(peaks[9], peaks[best])) <= Fraction(21, 20)
    gates = {
        "improved": hits[9] - hits[7] >= 2
        and all(per_type[9][i] >= per_type[7][i] for i in (0, 1)),
        "moreCorrect": hits[9] > hits[0] and hits[9] > hits[best],
        "betterThanPrior": hits[9] > hits[4],
        "aboveLast": hits[9] > hits[8],
        "aboveReversed": hits[9] > hits[10],
        "cost": cost,
    }
    return {
        **result,
        "seconds": [t / 10**9 for t in total],
        "perCorrect": [
            t / (h * 10**9) if h else None for t, h in zip(total, hits, strict=True)
        ],
        "medianSeconds": [(row[3] + row[4]) / (2 * 10**9) for row in times],
        "p95Seconds": [(7 * row[6] + 13 * row[7]) / (20 * 10**9) for row in times],
        "minSeconds": [row[0] / 10**9 for row in times],
        "maxSeconds": [row[7] / 10**9 for row in times],
        "peakMiB": [p / 2**20 for p in peaks],
        "extraMiB": [p / 2**20 for p in extras],
        "bestDirect": best,
        "hybridGain": hits[11] - hits[3],
        **gates,
        "superior": all(gates.values()),
    }


def _compare(key, actual, expected):
    if isinstance(expected, list):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            raise ValueError(f"Wrong dimensions for {key}")
        for item, reference in zip(actual, expected, strict=True):
            _compare(key, item, reference)
        return
    boolean = isinstance(actual, (bool, np.bool_))
    if expected is None:
        valid = actual is None
    elif isinstance(expected, bool):
        valid = boolean and bool(actual) == expected
    elif isinstance(expected, int):
        valid = isinstance(actual, Integral) and not boolean and int(actual) == expected
    else:
        valid = (
            isinstance(actual, Real)
            and not boolean
            and isfinite(actual)
            and isclose(actual, expected, rel_tol=0, abs_tol=1e-10)
        )
    if not valid:
        raise ValueError(f"Incorrect pulse summary field {key}")


def check(raw, yes, conflict, english, expected_order, primary):
    """Compare every registered metric using the supplied post-seal assignments."""
    _validate(raw, yes, conflict, english, expected_order)
    expected = _replay(raw, yes, conflict, english)
    if set(primary) != set(expected):
        raise ValueError("Missing or unexpected pulse summary fields")
    for name, value in expected.items():
        _compare(name, primary[name], value)
    return {**primary, "reproduced": True}
