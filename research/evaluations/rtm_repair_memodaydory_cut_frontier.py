"""Exact finite frontier for a single confidence threshold across all rows."""

from numbers import Integral

import numpy as np


def frontier(score, fallback, truth, row_cost, goal_hits, goal_work):
    """Return the achievable hit/work tradeoff for a common early-exit policy.

    Work counts only the supplied remaining row costs. A tie at the
    threshold exits. Crossing a confidence therefore sends its entire group
    to the fallback, including both signs of zero at the first such crossing.
    The last group represents no early exits even at the FP64 range limit.
    """
    if (
        type(score) is not np.ndarray
        or score.dtype != np.float64
        or score.ndim != 2
        or score.shape[1] != 8
        or not len(score)
        or not np.isfinite(score).all()
    ):
        raise ValueError("Expected a nonempty finite float64[n,8] score array")
    for labels in (fallback, truth):
        if (
            type(labels) is not np.ndarray
            or labels.shape != score.shape
            or labels.dtype != np.bool_
        ):
            raise ValueError("Expected matching boolean answers and truth")
    if (
        type(row_cost) is not np.ndarray
        or row_cost.shape != score.shape
        or not np.issubdtype(row_cost.dtype, np.integer)
        or (row_cost <= 0).any()
    ):
        raise ValueError("Expected a positive integer cost for every row")
    if not all(
        isinstance(g, Integral) and not isinstance(g, bool)
        for g in (goal_hits, goal_work)
    ):
        raise ValueError("Expected integer targets")
    goal_hits, goal_work = int(goal_hits), int(goal_work)

    # Collect changes before testing any policy. Float keys preserve all
    # finite FP64 confidence distinctions and equate +0 and -0.
    early_good = (score > 0) == truth
    hits = int(np.count_nonzero(early_good))
    changes = {}
    for value, before, after, cost in zip(
        score.flat,
        early_good.flat,
        (fallback == truth).flat,
        row_cost.flat,
        strict=True,
    ):
        key = abs(float(value))
        gain, price = changes.get(key, (0, 0))
        changes[key] = gain + int(after) - int(before), price + int(cost)

    # t=0 exits every row. Work then increases strictly, so a policy is
    # undominated exactly when it sets a new record for hits.
    work = 0
    pareto = [[hits, work]]
    for key in sorted(changes):
        gain, price = changes[key]
        hits += gain
        work += price
        if hits > pareto[-1][0]:
            pareto.append([hits, work])

    minimum = next((w for h, w in pareto if h >= goal_hits), None)
    maximum = next((h for h, w in reversed(pareto) if w <= goal_work), None)
    return {
        "reachable": minimum is not None and minimum <= goal_work,
        "minWorkAtHits": minimum,
        "maxHitsAtWork": maximum,
        "policies": len(changes) + 1,
        "pareto": pareto,
    }
