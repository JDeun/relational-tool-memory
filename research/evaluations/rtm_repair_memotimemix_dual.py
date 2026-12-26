"""Independent two-world dual bound for the mixed rule-pair policy."""

import numpy as np


def dual(reward):
    """Minimize the upper envelope of 28 affine payoffs on the unit interval."""
    reward = np.asarray(reward)
    if (
        reward.ndim != 3
        or reward.shape[1:] != (2, 28)
        or reward.dtype != np.float64
        or not np.isfinite(reward).all()
        or ((reward < 0) | (reward > 1)).any()
    ):
        raise ValueError("Expected finite float64 probabilities shaped (n, 2, 28)")

    intercept = reward[:, 1]
    slope = reward[:, 0] - intercept
    rows = np.arange(len(reward))
    t = np.full(len(reward), 0.5)
    step = 0.25
    # Any maximizing line supplies a valid subgradient, even at a tie.
    # Move to the midpoint of the half interval containing a minimizer.
    # Slopes have magnitude <= 1, so after 48 halvings the exact-arithmetic
    # objective error is at most 2**-49, including boundary optima.
    for _ in range(48):
        active = (intercept + t[:, None] * slope).argmax(axis=1)
        t += np.where(slope[rows, active] < 0, step, -step)
        step *= 0.5
    return (intercept + t[:, None] * slope).max(axis=1)
