"""Causal mixture reference for identity-preserving and uniform reactivation."""

import numpy as np


def _emissions():
    # Integrate direction and rate before either filter is updated.
    ab, ba = np.indices((9, 9))
    table = np.zeros((9, 9, 3))
    for i, rates in enumerate((range(3, 13), range(32, 51), [50])):
        for percent in rates:
            f = percent / 100
            x = (1 - f) ** ab * f**ba
            table[:, :, i] += x + x.T
        table[:, :, i] /= 2 * len(rates)
    return table


def _evidence(keys, counts, theta, table, uniform):
    stay, flip, move, sleep, wake, beta = theta
    n = len(keys)
    active = np.full((n, 3, 2), 1 / 6)
    dormant = np.zeros_like(active)
    log_density = np.empty((n, 23))
    # The last group's counts never contribute to any forecast.
    for t in range(23):
        a, b = counts[:, t].T
        strong, weak, null = table[a, b].T[:, :, None, None]
        likelihood = np.where(keys[:, t, :, None] == [0, 1], strong, weak)
        # Model comparison uses the unpowered likelihood, even though
        # the state estimate itself uses a tempered observation update.
        evidence = (active * likelihood + dormant * null).sum((1, 2))
        log_density[:, t] = np.log(evidence)

        live = active * likelihood**beta
        quiet = dormant * null**beta
        norm = (live + quiet).sum((1, 2), keepdims=True)
        live /= norm
        quiet /= norm
        per_flag = live.sum(-1, keepdims=True)
        other = np.roll(per_flag, 1, axis=1) + np.roll(per_flag, -1, axis=1)
        returning = quiet.mean((1, 2), keepdims=True) if uniform else quiet
        active = (
            stay * live
            + flip * live[:, :, ::-1]
            + (move / 4) * other
            + wake * returning
        )
        dormant = sleep * live + (1 - wake) * quiet
    return log_density


def weights(keys, counts, theta):
    """Probability of favoring the old relation before each of 24 observations."""
    keys, counts, theta = map(np.asarray, (keys, counts, theta))
    if (
        keys.ndim != 3
        or keys.shape[1:] != (24, 3)
        or not len(keys)
        or keys.dtype.kind not in "biu"
        or not ((keys == 0) | (keys == 1)).all()
    ):
        raise ValueError("Need three binary flags per group")
    if (
        counts.shape != (len(keys), 24, 2)
        or counts.dtype.kind not in "iu"
        or np.any(counts < 0)
        or np.any(counts > 8)
        or np.any(counts.sum(-1) > 8)
    ):
        raise ValueError("Need two nonnegative counts totaling at most eight")
    if (
        theta.shape != (6,)
        or theta.dtype.kind not in "fiu"
        or not np.isfinite(theta).all()
        or np.any(theta[:4] <= 0)
        or abs(theta[:4].sum(dtype=float) - 1) > 1e-12
        or not 0 < theta[4] < 1
        or not 0 < theta[5] <= 2
    ):
        raise ValueError("Invalid state transition or observation exponent")
    table = _emissions()
    args = keys, counts, theta.astype(float), table
    difference = _evidence(*args, uniform=False) - _evidence(*args, uniform=True)
    # Explicitly sum each discounted prefix of log likelihood ratios.
    lag = np.arange(24)[None, :] - np.arange(1, 24)[:, None]
    discount = np.where(lag >= 0, 0.8**lag, 0.0)
    return 1 / (1 + np.exp(-(difference @ discount)))
