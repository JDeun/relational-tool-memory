"""Optimistic strict-win bounds for a selected field of endpoint predictions."""

import numpy as np


def _boolean(x, name):
    if type(x) is not np.ndarray or x.shape != (8, 8) or x.dtype != np.bool_:
        raise ValueError(f"Expected boolean[8,8] for {name}")
    return x


def _minimum(capacity, need, omissions):
    """Return one minimum correction allocation, or None if none exists.

    Fixing any selected error helps every comparison that includes its
    scenario. With x_s fixes in scenario s and X total fixes, the full
    requirement is X >= need. Omitting s gives X - x_s >= omissions[s],
    so x_s lies in [0, min(capacity[s], X - omissions[s])]. For integer
    X, feasible allocations exist exactly when each upper bound is
    nonnegative and the sum of the bounds reaches X. Filling these bins in
    order constructs a witness. Try at most 65 totals, never row subsets.
    """
    for total in range(max(0, need, max(omissions)), sum(capacity) + 1):
        limits = [
            min(count, total - gap)
            for count, gap in zip(capacity, omissions, strict=True)
        ]
        if sum(limits) < total:
            continue
        remaining = total
        fixes = []
        for cap in limits:
            take = min(remaining, cap)
            fixes.append(take)
            remaining -= take
        return fixes
    return None


def envelope(y, chosen, default, controls, rows, pending):
    """Compare the all-correct-on-chosen oracle with frozen direct controls.

    The first axis indexes whole scenarios. rows[s,i] is the flattened
    physical row ID of that endpoint. The work bound allows any chosen
    pending row to exit, including one whose default answer was correct.
    It implies neither an attainable policy nor a reduction in peak RSS.
    """
    for name, array in (
        ("y", y),
        ("chosen", chosen),
        ("default", default),
        ("pending", pending),
    ):
        _boolean(array, name)
    if (
        type(rows) is not np.ndarray
        or rows.shape != (8, 8)
        or not np.issubdtype(rows.dtype, np.integer)
        or not np.array_equal(np.sort(rows.ravel()), np.arange(64))
    ):
        raise ValueError("Expected a permutation of physical row IDs 0 through 63")
    if not isinstance(controls, dict) or not controls:
        raise ValueError("Expected at least one direct control")

    correct = default == y
    by_scenario = correct.sum(axis=1)
    available = (chosen & ~correct).sum(axis=1)
    initial = int(by_scenario.sum())
    initial_left = initial - by_scenario
    best = initial + int(available.sum())
    best_left = best - by_scenario - available

    direct = {}
    for name, prediction in controls.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Expected nonempty control names")
        right = _boolean(prediction, name) == y
        hits = int(right.sum())
        left = hits - right.sum(axis=1)
        direct[name] = {
            "hits": hits,
            "omissionHits": left.tolist(),
            "bestGap": best - hits,
            "bestOmissionGaps": (best_left - left).tolist(),
        }
    strongest = max(item["hits"] for item in direct.values())
    strongest_left = np.max([item["omissionHits"] for item in direct.values()], axis=0)
    gaps = best_left - strongest_left
    witness = _minimum(
        available.tolist(),
        strongest + 1 - initial,
        (strongest_left + 1 - initial_left).tolist(),
    )
    possible = best > strongest and bool((gaps > 0).all())
    if possible != (witness is not None):
        raise ArithmeticError("Inconsistent strict-win bounds")

    batches = rows.astype(np.int64) // 8
    counts = np.bincount(batches[pending], minlength=8)
    drops = np.bincount(batches[chosen & pending], minlength=8)
    return {
        "possible": possible,
        "minimumFixes": None if witness is None else sum(witness),
        "minimumFixesByScenario": witness,
        "capacityByScenario": available.tolist(),
        "defaultHits": initial,
        "defaultOmissionHits": initial_left.tolist(),
        "chosenRows": int(chosen.sum()),
        "bestHits": best,
        "bestOmissionHits": best_left.tolist(),
        "bestGap": best - strongest,
        "bestOmissionGaps": gaps.tolist(),
        "strongestHits": strongest,
        "strongestOmissionHits": strongest_left.tolist(),
        "direct": direct,
        "pendingByBatch": counts.tolist(),
        "maxDropsByBatch": drops.tolist(),
        "minimumPendingByBatch": (counts - drops).tolist(),
    }
