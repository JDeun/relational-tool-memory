"""R5671. Price one more archive inspection against stopping for a query batch."""

from math import comb

import numpy as np


def graph(states):
    """Map each (K,a,x,c,z) to its mismatch and match children, each in b=0,1 order."""
    states = np.asarray(states)
    if (
        states.ndim != 2
        or states.shape[1] != 5
        or not len(states)
        or states.dtype.kind not in "iu"
    ):
        raise ValueError("Expected an integer state table with five columns")
    n = int(states[:, 0].max())
    # The five free nonnegative counts are x, a-x, K-a, z, c-z. The sixth,
    # n-K-c, is determined by their sum. This fixes the complete table size.
    if len(states) != comb(n + 5, 5) or not ((0 <= states) & (states <= n)).all():
        raise ValueError("Incomplete or out-of-range archive states")
    k, a, x, c, z = states.astype(np.int64, copy=False).T
    if not ((x <= a) & (a <= k) & (z <= c) & (c <= n - k)).all():
        raise ValueError("Inconsistent inspected and positive counts")
    # Encode the five digits directly so a shuffled input needs no dense n^5 map.
    base = n + 1
    code = (((k * base + a) * base + x) * base + c) * base + z
    order = np.argsort(code)
    sorted_code = code[order]
    if (sorted_code[1:] == sorted_code[:-1]).any():
        raise ValueError("Repeated archive state")
    child = np.full((len(states), 2, 2), -1, dtype=np.int64)
    for action, (available, step, bit) in enumerate(
        ((a < k, base**3, base**2), (c < n - k, base, 1))
    ):
        keys = code[available, None] + [step, step + bit]
        child[available, action] = order[np.searchsorted(sorted_code, keys)]
    return child


def solve(states, child, posterior, stop, horizons, price=0.015):
    """Return actions and total expected costs for each horizon and state.

    Stopping pays for every query. Inspecting one old record pays once, then
    follows the optimal continuation given the observed source-link bit.
    """
    states, child, horizons = map(np.asarray, (states, child, horizons))
    posterior, stop, price = (
        np.asarray(v, dtype=np.float64) for v in (posterior, stop, price)
    )
    if (
        child.dtype.kind != "i"
        or not np.array_equal(child, graph(states))
        or posterior.shape != (len(states), 4)
        or not (posterior > 0).all()
        or not (abs(posterior.sum(1) - 1) <= 1e-12).all()
        or stop.shape != (len(states),)
        or not (np.isfinite(stop) & (stop >= 0)).all()
        or horizons.ndim != 1
        or not len(horizons)
        or horizons.dtype.kind not in "iu"
        or not (horizons > 0).all()
        or price.ndim != 0
        or not np.isfinite(price)
        or price < 0
    ):
        raise ValueError(
            "Expected aligned states, transitions, posterior, losses and positive horizons"
        )

    # b=1 corresponds to 10 among mismatches and 11 among matches.
    p00, p01, p10, p11 = posterior.T
    rates = (p10 / (p01 + p10), p11 / (p00 + p11))
    states = states.astype(np.int64, copy=False)
    remaining = states[:, 0].max() - states[:, 1] - states[:, 3]
    value = horizons[:, None] * stop
    actions = np.zeros(value.shape, dtype=np.int8)
    for depth in range(1, int(remaining.max()) + 1):
        for branch, rate in enumerate(rates):
            idx = np.flatnonzero((remaining == depth) & (child[:, branch, 0] >= 0))
            no, yes = child[idx, branch].T
            low = value[:, no]
            trial = price + (low + (value[:, yes] - low) * rate[idx])
            # Strict improvements preserve stop, mismatch, match priority.
            better = trial < value[:, idx]
            value[:, idx] = np.where(better, trial, value[:, idx])
            actions[:, idx] = np.where(better, branch + 1, actions[:, idx])
    if not np.isfinite(value).all():
        raise ArithmeticError("Nonfinite archive policy cost")
    return actions, value
