"""R5653. Score precomputed marginal forecasts with per-draw response rates."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_probe_score as probe_score

FIELDS = probe_score.FIELDS


def evaluate(p, fitted, prevalence, actual, cost):
    """Return population losses and probe mass for every forecast in p.

    A fitted response pair may be shared or broadcast over the forecast axes.
    True prevalence and response rates enter only the outcome weights.
    """
    p, fitted, prevalence, actual, cost = (
        np.asarray(x, dtype=np.float64) for x in (p, fitted, prevalence, actual, cost)
    )
    if (
        not ((0 <= p) & (p <= 1)).all()
        or fitted.shape[-1:] != (2,)
        or not ((0 < fitted) & (fitted < 1)).all()
        or prevalence.ndim != 0
        or not 0 <= prevalence <= 1
        or actual.shape != (2,)
        or not ((0 <= actual) & (actual <= 1)).all()
        or cost.ndim != 0
        or not 0 <= cost < 1
    ):
        raise ValueError(
            "Expected valid forecasts, fitted and true reply rates, prevalence and cost"
        )

    rates = np.broadcast_to(fitted, (*p.shape, 2))
    low, high = rates[..., 0], rates[..., 1]
    avg = (1 - p) * low + p * high
    denominator = avg * (1 - avg)
    if not (denominator > 0).all():
        raise ValueError("Undefined conditional reply probability")
    gain = (p * (1 - p) * (high - low)) ** 2 / denominator
    probe = gain > cost
    no = p * (1 - high) / (1 - avg)
    yes = p * high / avg

    before = (1 - prevalence) * p**2 + prevalence * (1 - p) ** 2
    after = (
        (1 - prevalence) * (1 - actual[0]) * no**2
        + prevalence * (1 - actual[1]) * (1 - no) ** 2
        + (1 - prevalence) * actual[0] * yes**2
        + prevalence * actual[1] * (1 - yes) ** 2
    )
    return np.stack((before, np.where(probe, after + cost, before), probe), axis=-1)
