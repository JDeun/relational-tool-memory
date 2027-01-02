"""Independent finite-horizon costs for one mandatory inspection per four requests."""

from numbers import Integral

import numpy as np


def solve(p, weight, horizon):
    """Return values[t, available, k] and unconstrained savings[t-1, row, k].

    Requests are drawn independently. The row is visible before choosing
    whether to inspect. Values are total expected costs for t remaining
    requests at normal-direction probability k/128. Positive savings favor
    inspection. At the end of a block an unused inspection is mandatory.
    """
    if not isinstance(horizon, Integral) or horizon <= 0 or horizon % 4:
        raise ValueError("Expected a positive multiple of four requests")
    horizon = int(horizon)
    p, weight = np.asarray(p), np.asarray(weight)
    if p.ndim != 1 or not len(p) or weight.shape != p.shape:
        raise ValueError("Expected equally sized, nonempty probability vectors")
    for a in (p, weight):
        if (
            a.dtype.kind not in "iuf"
            or not np.isfinite(a).all()
            or (a < 0).any()
            or (a > 1).any()
        ):
            raise ValueError("Probabilities must be finite numbers in [0, 1]")
    p = p.astype(np.float64, copy=False)[:, None]
    weight = weight.astype(np.float64, copy=False)[:, None]
    if abs(weight.sum() - 1) > 1e-12:
        raise ValueError("Request probabilities must sum to one")

    grid = np.arange(129) / 128
    q = p * grid + (1 - p) * (1 - grid)
    risk = np.minimum(q, 1 - q)
    expected_risk = (weight * risk).sum(axis=0)
    skip_grid = 0.02 + 0.96 * grid

    # Joint masses of the normal direction and each possible inspection
    # response. Update on that response before advancing the hidden direction.
    positive = 0.1 + 0.8 * q
    normal_positive = (0.1 + 0.8 * p) * grid
    normal_negative = (0.9 - 0.8 * p) * grid
    next_positive = 0.02 + 0.96 * normal_positive / positive
    next_negative = 0.02 + 0.96 * normal_negative / (1 - positive)

    values = np.zeros((horizon + 1, 2, len(grid)), dtype=np.float64)
    savings = np.empty((horizon, len(p), len(grid)), dtype=np.float64)
    for t in range(1, horizon + 1):
        last = t % 4 == 1
        # A spent allowance renews exactly when the next block begins.
        spent = values[t - 1, int(last)]
        available = values[t - 1, 1]
        values[t, 0] = expected_risk + np.interp(skip_grid, grid, spent)
        skip = risk + np.interp(skip_grid, grid, available)
        inspect = (
            0.14
            + positive * np.interp(next_positive, grid, spent)
            + (1 - positive) * np.interp(next_negative, grid, spent)
        )
        savings[t - 1] = skip - inspect
        optimal = inspect if last else np.minimum(skip, inspect)
        values[t, 1] = (weight * optimal).sum(axis=0)
    return values, savings
