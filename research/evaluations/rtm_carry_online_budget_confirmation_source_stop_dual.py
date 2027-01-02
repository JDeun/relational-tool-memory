"""R5698. Independent Lagrange dual for the two regime loss caps."""

import numpy as np


def _axis(intercepts, costs, cap):
    """Maximize the lower envelope along one nonnegative multiplier axis."""
    # A rising line i first reaches the lower envelope of the nonincreasing
    # lines when it reaches *any* one of them. The last such crossing is the
    # first point where the nonincreasing envelope is minimal overall. To its
    # left the objective rises, to its right it cannot increase. A zero-cost
    # choice ensures there is always at least one strictly decreasing line.
    down = costs <= cap
    falling = intercepts[down]
    crossing = np.zeros(intercepts.shape[1])
    for i in np.flatnonzero(~down):
        times = (falling - intercepts[i]) / (costs[i] - costs[down])[:, None]
        np.maximum(crossing, times.min(axis=0), out=crossing)
    return (intercepts + (costs - cap)[:, None] * crossing).min(axis=0)


def dual(costs, priors, cap):
    """Return optimal expected loss differences, one per reversal prior.

    For a=(1-p,p) and nonnegative multipliers u, the dual objective is
    g(u) = min_i C_i·(a+u) - cap*sum(u). The zero row ensures g(u) <= 0.
    If both multipliers are positive, scale a+u by t in (0,1) until
    v=t*(a+u)-a first reaches an axis. Then g(v)=t*g(u)+(1-t)*cap > g(u).
    Hence the origin and the two axes suffice, including p=0 and p=1.
    """
    costs, priors, cap = map(np.asarray, (costs, priors, cap))
    if (
        any(
            v.dtype.kind not in "iuf" or not np.isfinite(v).all()
            for v in (costs, priors, cap)
        )
        or costs.ndim != 2
        or costs.shape[1] != 2
        or not (costs == 0).all(axis=1).any()
        or priors.ndim != 1
        or not ((priors >= 0) & (priors <= 1)).all()
        or cap.ndim != 0
        or not cap > 0
    ):
        raise ValueError(
            "Expected finite two-regime costs including a zero row, priors and a positive cap"
        )
    c = costs.astype(np.float64, copy=False)
    p = priors.astype(np.float64, copy=False)
    limit = float(cap)
    intercepts = c[:, :1] * (1 - p) + c[:, 1:] * p
    best = intercepts.min(axis=0)
    for column in c.T:
        best = np.maximum(best, _axis(intercepts, column, limit))
    if not np.isfinite(best).all():
        raise ArithmeticError("Nonfinite dual objective")
    return best
