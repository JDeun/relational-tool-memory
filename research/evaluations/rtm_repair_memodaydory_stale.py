"""Paired distributions when both readers rely on stale choices in the same situations."""

from collections import Counter
from math import comb

import numpy as np


def _changes(a, b, y):
    if (
        any(not isinstance(t, np.ndarray) or t.dtype != np.bool_ for t in (a, b, y))
        or a.shape != b.shape
        or a.shape != y.shape
        or a.ndim != 3
        or a.shape[2] != 2
        or not 1 <= len(a) <= 8
        or a.shape[1] < 1
    ):
        raise ValueError("Expected two complete Boolean sources per query")
    conflict = y[..., 0] != y[..., 1]

    def counts(t):
        hits = (t == y).sum(2)
        # On a conflicting pair, the two source choices complement each other.
        return int(hits.sum()), (2 * ((1 - hits) * conflict).sum(1)).tolist()

    x, dx = counts(a)
    z, dz = counts(b)
    return (x, z), tuple(zip(dx, dz, strict=True))


def _fold(start, changes):
    dist = [Counter({start: 1})] + [Counter() for _ in changes]
    for j, (u, v) in enumerate(changes):
        for k in range(j, -1, -1):
            for (x, z), multiplicity in dist[k].items():
                dist[k + 1][x + u, z + v] += multiplicity
    return dist


def distribution(a, b, y):
    return _fold(*_changes(a, b, y))


def _range(start, deltas, k):
    ordered = sorted(deltas)
    return [start + sum(ordered[:k]), start + sum(ordered[len(ordered) - k :])]


def summarize(a, b, y, ta, tb):
    if any(type(t) is not int or t <= 0 for t in (ta, tb)):
        raise ValueError("Positive integer total times are required")
    from rtm_repair_memodaydory_stalecheck import compare_counts, enumerate_swaps

    start, changes = _changes(a, b, y)
    dist = _fold(start, changes)
    independent = enumerate_swaps(a, b, y, ta, tb)
    if dist != independent:
        raise ArithmeticError("Source swaps disagree with recurrence")
    ha, hb = start
    n = len(a)
    results = []
    for k, counts in enumerate(dist):
        total = comb(n, k)
        if sum(counts.values()) != total:
            raise ArithmeticError("Incomplete mask population")
        extrema = []
        for l, r in ((1, 1), (21 * tb, 20 * ta)):
            baseline = l * ha - r * hb
            shifts = [l * u - r * v for u, v in changes]
            bound = _range(baseline, shifts, k)
            vals = [l * x - r * z for x, z in counts]
            observed = sum((l * x - r * z) * m for (x, z), m in counts.items())
            if [min(vals), max(vals)] != bound or observed * n != total * (
                n * baseline + k * sum(shifts)
            ):
                raise ArithmeticError("Failed sorted extrema or fixed-cardinality mean")
            extrema.append(bound)
        win = tie = cost = both = undefined = 0
        for (x, z), m in counts.items():
            passes = x > 0 and z > 0 and 21 * tb * x >= 20 * ta * z
            win += m * (x > z)
            tie += m * (x == z)
            undefined += m * (min(x, z) == 0)
            cost += m * passes
            both += m * (passes and x > z)
        check = {"wins": win, "ties": tie, "costPass": cost, "joint": both}
        if check != compare_counts(independent[k], ta, tb):
            raise ArithmeticError("Paired budget comparison changed")
        results.append(
            {
                "flipped": k,
                "masks": total,
                "gap": extrema[0],
                "slack": extrema[1],
                "undefined": undefined,
                **check,
            }
        )
    return results
