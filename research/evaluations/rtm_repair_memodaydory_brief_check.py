"""Independent audit of the 32-path Dory full and brief formula comparison."""

from statistics import median, quantiles

import numpy as np
from rtm_repair_memodaydory_equal_check import _array
from rtm_repair_memodaydory_route_check import _counts, _matches

DIRECT = (1, 2, 5, 6, 7, 12, 13, 14, 15, 18, 19, 20, 25, 26, 27, 28, 29, 30, 31)
CANDIDATE = 21


def _validate(raw, yes, conflict, english, expected_order):
    _array(yes, (8, 4, 2), np.bool_, "answers")
    _array(conflict, (8, 4), np.bool_, "conflict")
    _array(english, (8, 4), np.bool_, "language")
    if not np.array_equal(yes[..., 0] ^ yes[..., 1], conflict):
        raise ValueError("Conflict mask disagrees with paired answers")
    shared = _array(raw.get("shared"), (8, 4), np.bool_, "shared")
    numeric = _array(raw.get("numeric"), (8, 4), np.bool_, "numeric")
    if shared.sum() != 8 or numeric.sum() != 16 or (shared & ~numeric).any():
        raise ValueError("Expected eight shared pairs among sixteen numeric pairs")
    scores = _array(raw.get("scores"), (32, 8, 4, 2), np.float32, "scores")
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    # Addition must occur in float32, including near the decision boundary.
    for target, source in enumerate((2, 7, 15, 20), 28):
        shifted = scores[source] + np.float32(0.8)
        if not np.array_equal(scores[target].view(np.uint32), shifted.view(np.uint32)):
            raise ValueError(f"Incorrect float32 offset for path {target}")
    order = _array(raw.get("order"), (8, 32), np.int64, "order")
    if not np.array_equal(order, expected_order) or any(
        sorted(row) != list(range(32)) for row in order.tolist()
    ):
        raise ValueError("Invalid comparison schedule")
    sizes = ("lengths", "isolatedLengths")
    for name in (*sizes, "ns", "peak", "baseline"):
        shape = (2, 8, 8) if name in sizes else (32, 8)
        if (_array(raw.get(name), shape, np.int64, name) <= 0).any():
            raise ValueError(f"Nonpositive {name}")
    if (raw["isolatedLengths"] >= raw["lengths"]).any():
        raise ValueError("Isolated prompts must be shorter within each condition")
    formula = _array(raw.get("formulaLengths"), (8, 8), np.int64, "formulaLengths")
    numeric_rows = np.repeat(numeric, 2, axis=1)
    normalized = raw["isolatedLengths"][1]
    if (formula[numeric_rows] <= normalized[numeric_rows]).any() or not np.array_equal(
        formula[~numeric_rows], normalized[~numeric_rows]
    ):
        raise ValueError("Only numeric prompts must grow on both sides of each pair")
    brief = _array(raw.get("briefLengths"), (8, 8), np.int64, "briefLengths")
    if (
        (brief <= 0).any()
        or (brief[numeric_rows] >= formula[numeric_rows]).any()
        or not np.array_equal(brief[~numeric_rows], normalized[~numeric_rows])
    ):
        raise ValueError(
            "Only numeric prompts must shorten relative to the full formula"
        )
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
        "improved": hits[c] >= hits[8] + 2
        and all(x >= y for x, y in zip(by[c], by[8], strict=True)),
        "moreCorrect": hits[c] > max(hits[0], hits[resources["bestDirect"]]),
        "betterThanPrior": all(hits[c] > hits[k] for k in (3, 4, 9, 10, 11)),
        "source": all(hits[c] > hits[k] for k in (16, 17, 22, 23, 24)),
    }
    audited = {
        **counts,
        **resources,
        **gates,
        "superior": resources["cost"] and all(gates.values()),
    }
    for key, expected in audited.items():
        if key not in saved or not _matches(saved[key], expected):
            raise ValueError(f"Incorrect brief formula field {key}")
    return {**{k: saved[k] for k in audited}, "reproduced": True}
