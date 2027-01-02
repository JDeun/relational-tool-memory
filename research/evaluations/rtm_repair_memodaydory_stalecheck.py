"""Exhaustive common report-swap audit, with fixed answers and runtime."""

from collections import Counter
from functools import cache

import numpy as np


def _validate_times(ta, tb):
    if type(ta) is not int or type(tb) is not int or min(ta, tb) <= 0:
        raise ValueError("Totals must be positive Python integers")


@cache
def _steps(n):
    # Consecutive Gray masks toggle just one scenario. Only the traversal
    # depends on n, so it can be reused across independent calls.
    steps = []
    previous = 0
    for i in range(1, 1 << n):
        mask = i ^ (i >> 1)
        bit = previous ^ mask
        steps.append((bit.bit_length() - 1, 1 if mask & bit else -1, mask.bit_count()))
        previous = mask
    return tuple(steps)


def _hits(pred, y):
    normal = (pred == y).sum(axis=(1, 2)).tolist()
    swapped = (pred[..., ::-1] == y).sum(axis=(1, 2)).tolist()
    return sum(normal), [s - h for s, h in zip(swapped, normal, strict=True)]


def enumerate_swaps(a, b, y, ta, tb):
    """Count paired hits at every swap mask, grouped by its number of set bits."""
    _validate_times(ta, tb)
    if any(not isinstance(x, np.ndarray) or x.dtype != np.bool_ for x in (a, b, y)):
        raise ValueError("Expected boolean arrays")
    if a.shape != y.shape or b.shape != y.shape or y.ndim != 3:
        raise ValueError("Prediction and answer shapes must match (n, q, 2)")
    n, q, sides = y.shape
    if not 1 <= n <= 8 or q < 1 or sides != 2:
        raise ValueError("Expected 1..8 scenarios with at least one A/B question")
    ha, da = _hits(a, y)
    hb, db = _hits(b, y)
    groups = [Counter() for _ in range(n + 1)]
    groups[0][ha, hb] = 1
    for scenario, direction, k in _steps(n):
        ha += direction * da[scenario]
        hb += direction * db[scenario]
        groups[k][ha, hb] += 1
    return groups


def compare_counts(counts, ta, tb):
    """Count masks satisfying relative accuracy and 105% time-per-correct gates."""
    _validate_times(ta, tb)
    wins = ties = cost = joint = 0
    left, right = 20 * ta, 21 * tb
    for (ha, hb), freq in counts.items():
        if any(type(i) is not int or i < 0 for i in (ha, hb, freq)):
            raise ValueError("Hits and frequencies must be nonnegative Python integers")
        win = ha > hb
        passed = ha > 0 and hb > 0 and left * hb <= right * ha
        if win:
            wins += freq
        elif ha == hb:
            ties += freq
        if passed:
            cost += freq
            if win:
                joint += freq
    return {"wins": wins, "ties": ties, "costPass": cost, "joint": joint}
