"""Independent audit of the 16-path Dory selective early-write comparison."""

from statistics import median, quantiles

import numpy as np
from rtm_repair_memodaydory_equal_check import _array
from rtm_repair_memodaydory_route_check import _counts, _matches

DIRECT = (1, 2, 3, 4, 5, 11, 12, 13, 14, 15)
CANDIDATE = 9


def _finite(raw, name, shape):
    x = _array(raw.get(name), shape, np.float32, name)
    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite {name}")
    return x


def _switch(values, mask, name):
    """The first two traces are fixed choices, the last two complementary."""
    for output, a, b in ((2, 0, 1), (3, 1, 0)):
        expected = np.where(mask, values[a], values[b])
        if not np.array_equal(values[output], expected):
            raise ValueError(f"Wrong conditional {name} on path {output + 7}")


def _controls(scores, mask):
    for target, source in ((4, 2), (5, 3)):
        shifted = scores[source] + np.float32(0.8)
        if not np.array_equal(scores[target].view(np.uint32), shifted.view(np.uint32)):
            raise ValueError(f"Incorrect float32 offset for path {target}")
    for target, source in ((11, 4), (12, 3), (13, 5)):
        expected = np.where(mask, scores[source], scores[2])
        if not np.array_equal(scores[target], expected):
            raise ValueError(f"Incorrect switched control for path {target}")
    for target, source in ((14, 2), (15, 3)):
        values = scores[source]
        mean = values.mean(axis=-1, keepdims=True, dtype=np.float32)
        expected = np.where(mask, values - mean, mean)
        if not np.array_equal(scores[target], expected):
            raise ValueError(f"Incorrect paired control for path {target}")


def _validate(raw, yes, conflict, english, expected_order):
    _array(yes, (8, 4, 2), np.bool_, "answers")
    _array(conflict, (8, 4), np.bool_, "conflict")
    _array(english, (8, 4), np.bool_, "language")
    if not np.array_equal(yes[..., 0] ^ yes[..., 1], conflict):
        raise ValueError("Conflict mask disagrees with paired answers")
    shared = _array(raw.get("shared"), (8, 4), np.bool_, "shared")
    numeric = _array(raw.get("numeric"), (8, 4), np.bool_, "numeric")
    signal = _array(raw.get("signal"), (8, 4), np.bool_, "signal")
    if (
        shared.sum() != 4
        or numeric.sum() != 16
        or signal.sum() != 24
        or not np.array_equal(shared, numeric & ~signal)
    ):
        raise ValueError("Inconsistent signal, numeric, shared or conflict partition")
    groups = (
        signal & conflict,
        signal & ~conflict,
        ~signal & ~conflict,
        ~signal & conflict,
    )
    for mask in (numeric, ~numeric):
        if tuple((mask & g).sum() for g in groups) != (8, 4, 4, 0):
            raise ValueError("Invalid conflict and signal counts within question type")
    scores = _finite(raw, "scores", (16, 8, 4, 2))
    mask = signal[..., None]
    _switch(scores[7:11], mask, "scores")
    _controls(scores, mask)
    token_mask = np.repeat(signal, 2, axis=1)[..., None]
    for name in ("early", "h42", "vectors", "diag"):
        trace = _finite(raw, name, (4, 8, 8, 6 if name == "diag" else 3072))
        _switch(trace, token_mask, name)
    order = _array(raw.get("order"), (8, 16), np.int64, "order")
    if not np.array_equal(order, expected_order) or any(
        sorted(row) != list(range(16)) for row in order.tolist()
    ):
        raise ValueError("Invalid comparison schedule")
    for name in ("ns", "peak", "baseline"):
        if (_array(raw.get(name), (16, 8), np.int64, name) <= 0).any():
            raise ValueError(f"Nonpositive {name}")
    if (raw["baseline"] > raw["peak"]).any():
        raise ValueError("Peak below baseline RSS")


def _resources(raw, hits):
    batches = raw["ns"].tolist()
    elapsed = list(map(sum, batches))
    peaks = list(map(max, raw["peak"].tolist()))
    extra = list(map(max, (raw["peak"] - raw["baseline"]).tolist()))
    best = min(DIRECT, key=lambda k: (-hits[k], elapsed[k], k))
    # Cross-multiply in Python integers before converting any units.
    c = CANDIDATE
    cost = (
        hits[c] > 0
        and hits[best] > 0
        and 20 * elapsed[c] * hits[best] <= 21 * elapsed[best] * hits[c]
        and 20 * peaks[c] <= 21 * peaks[best]
    )
    return {
        "seconds": [t / 10**9 for t in elapsed],
        "perCorrect": [
            t / (n * 10**9) if n else None for t, n in zip(elapsed, hits, strict=True)
        ],
        "medianSeconds": [median(row) / 10**9 for row in batches],
        "p95Seconds": [
            quantiles(row, n=20, method="inclusive")[-1] / 10**9 for row in batches
        ],
        "minSeconds": [min(row) / 10**9 for row in batches],
        "maxSeconds": [max(row) / 10**9 for row in batches],
        "peakMiB": [p / 2**20 for p in peaks],
        "extraMiB": [p / 2**20 for p in extra],
        "bestDirect": best,
        "cost": cost,
    }


def check(raw, yes, conflict, english, expected_order, saved):
    """Check paired outcomes and measured costs against the saved scorecard."""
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
            raise ValueError(f"Incorrect toggle field {key}")
    return {**{k: saved[k] for k in audited}, "reproduced": True}
