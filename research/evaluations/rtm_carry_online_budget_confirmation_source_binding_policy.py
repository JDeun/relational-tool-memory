"""Choose a link audit or current sentinel using only pre-action information."""

import numpy as np

AUDIT_COST = 0.015
FLIP = 0.12


def _probability(value, upper=1.0):
    x = np.asarray(value)
    if x.dtype.kind not in "iuf" or not ((x >= 0) & (x <= upper)).all():
        raise ValueError(f"Expected probabilities in [0, {upper}]")
    return x.astype(np.float64, copy=False)


def _code(value, shape, low, high):
    x = np.asarray(value)
    if x.dtype.kind not in "iub" or not ((x >= low) & (x <= high)).all():
        raise ValueError(f"Expected integer codes in [{low}, {high}]")
    return np.broadcast_to(x.astype(np.intp, copy=False), shape)


def _variance(p):
    return p * (1 - p)


def choose(u, eps, drift, price, c):
    """Return five conditional forecasts, three expected costs and the best action.

    The forecasts are ordered prior, audit good, audit bad, sentinel 0, sentinel 1.
    Ties favor the first action in the order no check, audit, sentinel. Parameters
    may be scalar or broadcastable to the leading dimensions of u.
    """
    u = _probability(u)
    if u.shape[-1:] != (2,):
        raise ValueError("Expected forecasts for the reported and swapped links")
    shape = u.shape[:-1]
    eps = np.broadcast_to(_probability(eps, 0.5), shape)
    drift = np.broadcast_to(_probability(drift, 0.5), shape)
    price = np.broadcast_to(_probability(price), shape)
    c = _code(c, shape, 0, 1)

    good = drift + (1 - 2 * drift) * u[..., 0]
    bad = drift + (1 - 2 * drift) * u[..., 1]
    prior = (1 - eps) * good + eps * bad
    audit = AUDIT_COST + ((1 - eps) * _variance(good) + eps * _variance(bad))

    # The raw sentinel bit equals c XOR target XOR an independent noise bit.
    # Work in raw-bit order so resolution never needs to see the orientation.
    like0 = np.where(c == 0, FLIP, 1 - FLIP)
    yes0 = prior * like0
    yes1 = prior * (1 - like0)
    mass0 = yes0 + (1 - prior) * (1 - like0)
    mass1 = yes1 + (1 - prior) * like0
    probe0, probe1 = yes0 / mass0, yes1 / mass1
    probe = price + (mass0 * _variance(probe0) + mass1 * _variance(probe1))
    table = np.stack((prior, good, bad, probe0, probe1), axis=-1)
    risks = np.stack((_variance(prior), audit, probe), axis=-1)
    return table, risks, np.argmin(risks, axis=-1)


def resolve(table, action, bad, bit):
    """Read the chosen forecast. Use -1 for unobserved feedback on unused actions."""
    table = _probability(table)
    if table.shape[-1:] != (5,):
        raise ValueError("Expected five conditional forecasts")
    shape = table.shape[:-1]
    action = _code(action, shape, 0, 2)
    bad = _code(bad, shape, -1, 1)
    bit = _code(bit, shape, -1, 1)
    if ((action == 1) & (bad == -1)).any() or ((action == 2) & (bit == -1)).any():
        raise ValueError("Missing feedback for the chosen action")
    index = np.where(action == 1, 1 + bad, np.where(action == 2, 3 + bit, 0))
    return np.take_along_axis(table, index[..., None], axis=-1)[..., 0]
