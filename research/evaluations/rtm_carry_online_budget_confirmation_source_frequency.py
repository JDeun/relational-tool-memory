"""R5652. Ignore the current history and predict from past reply frequencies."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_probe_score as probe_score

FIELDS = probe_score.FIELDS


def _estimate(draws, fitted):
    """Pool historical replies across rows, using only training response rates."""
    draws = np.asarray(draws)
    if (
        draws.ndim < 2
        or draws.shape[-1] != 2
        or not draws.shape[-2]
        or draws.dtype.kind not in "iuf"
        or not (draws >= 0).all()
        or (draws.dtype.kind == "f" and not (draws == np.floor(draws)).all())
    ):
        raise ValueError("Expected nonnegative integer counts by row and bit")
    totals = draws.sum(axis=-2, dtype=np.float64)
    n = totals.sum(-1)
    if not (np.isfinite(n) & (n > 0)).all():
        raise ValueError("Each history needs a finite positive number of replies")
    low, high = fitted
    return np.asarray(np.clip((totals[..., 1] / n - low) / (high - low), 0, 1))


def evaluate(draws, prevalence, fitted, actual, cost):
    """Return one constant forecast and three population scores per draw.

    Only the scoring weights depend on true class prevalence and reply rates.
    Every query in a draw receives the same forecast and probe decision.
    """
    prevalence, fitted, actual, cost = (
        np.asarray(x, dtype=np.float64) for x in (prevalence, fitted, actual, cost)
    )
    if (
        prevalence.ndim != 0
        or not 0 <= prevalence <= 1
        or fitted.shape != (2,)
        or not ((0 < fitted) & (fitted < 1)).all()
        or fitted[0] == fitted[1]
        or actual.shape != (2,)
        or not ((0 <= actual) & (actual <= 1)).all()
        or cost.ndim != 0
        or not 0 <= cost < 1
    ):
        raise ValueError(
            "Expected a prevalence, distinct fitted rates, actual rates and cost"
        )

    p = _estimate(draws, fitted)
    low, high = fitted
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
    selected = np.where(probe, after + cost, before)
    return p, np.stack((before, selected, probe), axis=-1)
