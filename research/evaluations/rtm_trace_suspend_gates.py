"""Independent paired-stream decision criteria for suspended relation memory."""

import numpy as np


def _clear(delta, minimum):
    mean = delta.mean(axis=-1)
    se = delta.std(axis=-1, ddof=1) / np.sqrt(delta.shape[-1])
    return (mean >= minimum) & (mean > 2 * se)


def verify(pair, rates, choice):
    """Return one Boolean decision per model for each preregistered criterion."""
    pair = np.asarray(pair, dtype=np.float64)
    rates = np.asarray(rates, dtype=np.float64)
    choice = np.asarray(choice)
    if pair.shape != (2, 16, 5, 256) or not np.isfinite(pair).all():
        raise ValueError("invalid stream costs")
    if rates.shape != (2, 16, 5, 4) or not np.isfinite(rates).all():
        raise ValueError("invalid status rates")
    if choice.shape != (2, 16, 5, 256, 24) or choice.dtype != np.bool_:
        raise ValueError("invalid sharing decisions")
    # Before the seventeenth outcome the two histories are indistinguishable.
    if not np.array_equal(choice[:, :, 3, :, :17], choice[:, :, 4, :, :17]):
        raise ValueError("decisions diverge before the return can be observed")

    saved = pair - pair[:, :1]
    safe_price = saved.mean(axis=-1) >= -(0.005 + 1e-12)
    safe_silent = (rates[:, :1, :, 2] <= rates[:, :, :, 2] + 1e-12).all(axis=-1)
    beat = (
        _clear(saved[:, :, 0], 0.005) & safe_price[:, :, 1:].all(axis=-1) & safe_silent
    )

    shares = choice[:, 0, 3:5, :, -8:].mean(axis=-1)
    recovery = (
        _clear(shares[:, 1] - shares[:, 0], 0.20)
        & safe_price[:, 6].all(axis=-1)
        & safe_silent[:, 6]
    )
    dormant = (
        _clear(saved[:, 5, 4], 0.005)
        & safe_price[:, 5, :4].all(axis=-1)
        & safe_silent[:, 5]
    )
    return {
        "recovery": recovery,
        "relation": beat[:, 13:16].all(axis=-1),
        "unique": beat[:, 1:16].all(axis=-1),
        "dormant": dormant,
    }
