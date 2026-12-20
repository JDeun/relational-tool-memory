"""R5654. Prior adjustment and population scores with per-forecast reply rates."""

from math import prod

import numpy as np
import rtm_carry_online_budget_confirmation_source_probe_score as probe_score

FIELDS = probe_score.FIELDS
CHUNK_ELEMENTS = probe_score.CHUNK_ELEMENTS


def adjust(p, prior):
    """Update balanced-class probabilities to a supplied interior class prior."""
    p, prior = np.asarray(p, dtype=np.float64), np.asarray(prior, dtype=np.float64)
    if not ((0 <= p) & (p <= 1)).all() or not ((0 < prior) & (prior < 1)).all():
        raise ValueError("Expected probabilities and interior priors")
    high = prior * p
    return high / (high + (1 - prior) * (1 - p))


def evaluate(law, forecasts, fitted, actual, cost):
    """Return [..., field] scores for [..., row] forecasts on one three-path law."""
    law, fitted, actual, cost = (
        np.asarray(x, dtype=np.float64) for x in (law, fitted, actual, cost)
    )
    forecasts = np.asarray(forecasts)
    if (
        forecasts.ndim < 1
        or forecasts.dtype.kind not in "iuf"
        or law.shape != (forecasts.shape[-1], 3, 2)
        or not (law >= 0).all()
        or not abs(law.sum() - 1) < 1e-12
        or not (law.sum((0, 2)) > 0).all()
        or fitted.shape[-1:] != (2,)
        or not ((0 < fitted) & (fitted < 1)).all()
        or actual.shape != (2,)
        or not ((0 <= actual) & (actual <= 1)).all()
        or cost.ndim != 0
        or not 0 <= cost < 1
    ):
        raise ValueError("Invalid law, forecasts, reply rates or cost")
    shape = forecasts.shape[:-1]
    n = prod(shape)
    rates = np.broadcast_to(fitted, (*shape, 2)).reshape(n, 2)
    result = np.empty((n, len(FIELDS)))
    weight = law.sum(1)
    mass = weight.sum(1)
    w0, w1 = weight.T
    no0, no1 = (weight * (1 - actual)).T
    yes0, yes1 = (weight * actual).T
    width = max(1, CHUNK_ELEMENTS // len(law))
    # Flatten only contiguous batches. Broadcast or transposed forecasts can
    # otherwise create a full duplicate before the first chunk is evaluated.
    flat = forecasts.reshape(n, len(law)) if forecasts.flags.c_contiguous else None
    for start in range(0, n, width):
        stop = min(n, start + width)
        if flat is not None:
            chunk = flat[start:stop]
        elif shape:
            chunk = forecasts[np.unravel_index(np.arange(start, stop), shape)]
        else:
            chunk = forecasts[None]
        p = np.asarray(chunk, dtype=np.float64)
        if not ((0 <= p) & (p <= 1)).all():
            raise ValueError("Expected probabilities for every forecast")
        low, high = rates[start:stop, :1], rates[start:stop, 1:]
        avg = (1 - p) * low + p * high
        denominator = avg * (1 - avg)
        if not (denominator > 0).all():
            raise ValueError("Undefined conditional reply probability")
        gain = (p * (1 - p) * (high - low)) ** 2 / denominator
        probe = gain > cost
        no = p * (1 - high) / (1 - avg)
        yes = p * high / avg
        before = w0 * p**2 + w1 * (1 - p) ** 2
        after = (
            no0 * no**2 + no1 * (1 - no) ** 2 + yes0 * yes**2 + yes1 * (1 - yes) ** 2
        )
        rate = (mass * probe).sum(1)
        result[start:stop, 0] = before.sum(1)
        result[start:stop, 1] = np.where(probe, after, before).sum(1) + cost * rate
        result[start:stop, 2] = rate
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite recheck score")
    return result.reshape(*shape, len(FIELDS))
