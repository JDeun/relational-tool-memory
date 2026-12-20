"""R5912. Audit expected savings by decomposing posterior squared errors."""

import numpy as np
import rtm_noisy_plan as noisy

_SHAPE = (3, 2, 2, 2, 48)
_FEE = 0.04
_Q = 0.25


def _reports(rate):
    """Probabilities of reports 0 and 1, and the flip probability given each."""
    flip = _Q * np.stack((rate, 1 - rate), axis=-1)
    stable = (1 - _Q) * np.stack((1 - rate, rate), axis=-1)
    mass = stable + flip
    return mass, flip / mass


def _expected(prob, original):
    rates, weights = noisy.settings()
    history = weights.sum(axis=-1)
    # A single report has a likelihood affine in its actual error rate.
    # Condition on the count before computing the true posterior for each law.
    actual = (weights @ noisy.GRID) / history
    mass, truth = _reports(actual)
    ideal = (mass * (truth - _Q) ** 2).sum(axis=-1)

    lam = np.arange(101)[:, None] / 100
    assumed = (1 - lam) * rates[2, :, 0] + lam * rates[4, :, 0]
    assumed_mass, estimate = _reports(assumed)
    assumed_gain = (assumed_mass * (estimate - _Q) ** 2).sum(axis=-1)
    deviation = (truth[:, None] - estimate[None]) ** 2
    net = ideal[:, None] - (mass[:, None] * deviation).sum(axis=-1)

    # The decision depends only on assumed noise and the original budget.
    # Average across both orientations and all 48 requests, including skips.
    strength = (2 * prob - 1) ** 2
    value = assumed_gain.reshape(101, 9, 1, 1, 1, 1, 1) * strength
    buy = original & (np.round(value, 14) > _FEE)
    signal = (buy * strength).mean(axis=(-2, -1))
    checks = buy.mean(axis=(-2, -1))
    return np.einsum("eh,elh,lh...->el...", history, net, signal) - _FEE * np.einsum(
        "eh,lh...->el...", history, checks
    )


def verify(prob, original, benefit):
    """Return the largest discrepancy across both environments and all policies."""
    prob, original, benefit = map(np.asarray, (prob, original, benefit))
    if (
        prob.shape != _SHAPE
        or prob.dtype.kind != "f"
        or not ((0 <= prob) & (prob <= 1)).all()
    ):
        raise ValueError("Invalid semantic probabilities")
    if (
        original.shape != _SHAPE
        or original.dtype != bool
        or (original.sum(axis=-1) > 12).any()
    ):
        raise ValueError("Invalid original selection or exceeded budget")
    if (
        benefit.shape != (2, 101, 3, 2, 2)
        or benefit.dtype.kind != "f"
        or not np.isfinite(benefit).all()
    ):
        raise ValueError("Expected finite savings by environment and history weight")
    expected = _expected(prob.astype(float, copy=False), original)
    error = float(np.max(np.abs(expected - benefit)))
    if not np.isfinite(error) or error > 1e-12:
        raise ValueError(f"Posterior savings differ by {error:.17g}")
    return error
