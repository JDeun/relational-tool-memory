"""Independent six-allocation audit of robust pre-purchase Brier savings."""

import numpy as np
from rtm_exemplar_fit import HYP

_TOL = 1e-12
_CELL = (256, 24, 4)


def _finite(x, shape):
    x = np.asarray(x)
    if x.shape != shape or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
        raise ValueError(f"Expected finite inputs with shape {shape}")
    return x.astype(np.float64, copy=False)


def _enumerate(prob, prior, drift, rates, strength):
    linear, quadratic, saving = np.zeros((3, 2, *_CELL))
    for assignment, weight in zip(HYP, prob.T, strict=True):
        remaining = np.array([np.delete(assignment, i) for i in range(4)])
        before = prior - remaining
        for f in (0, 1):
            # HYP=1 denotes message zero, whereas report zero means message zero.
            accurate = assignment == (1 - f)
            likelihood = np.where(
                accurate, 1 - rates[:, :, None, None], rates[:, :, None, None]
            )
            joint = likelihood * weight[None, None, :, None]
            delta = drift[..., f, :]
            linear -= joint * (2 * before * delta).sum(axis=-1)
            quadratic += joint * (delta**2).sum(axis=-1)
            # Independently compare actual losses at the submitted strength.
            after = before + strength[..., None] * delta
            saving += joint * (before**2 - after**2).sum(axis=-1)
    return linear, quadratic, saving


def _upper_bound(a, b, strength):
    # Every convex combination of endpoint gains bounds their minimum from
    # above. Use both single endpoints plus a mixture that cancels slopes
    # at the candidate when the two slopes have opposite signs.
    slope = a - 2 * strength * b
    diff = slope[0] - slope[1]
    mix = np.divide(-slope[1], diff, out=np.zeros_like(diff), where=diff != 0)
    upper = np.full(_CELL, np.inf)
    for w in (0.0, 1.0, np.clip(mix, 0, 1)):
        linear = w * a[0] + (1 - w) * a[1]
        curvature = w * b[0] + (1 - w) * b[1]
        # The tangent at the candidate gives a global upper bound for a
        # concave quadratic, even when it is constant or nearly flat.
        at = strength * (linear - strength * curvature)
        derivative = linear - 2 * strength * curvature
        tangent = at + np.maximum(-strength * derivative, (1 - strength) * derivative)
        upper = np.minimum(upper, tangent)
    return upper


def compare(scores, prior, drift, rates, a, b, strength, value):
    """Return the largest absolute replay error or optimality gap for one reader."""
    scores = _finite(scores, (24, 6))
    prior = _finite(prior, (24, 4, 3))
    drift = _finite(drift, (*_CELL, 2, 3))
    rates = _finite(rates, (2, 256))
    a, b = (_finite(v, (2, *_CELL)) for v in (a, b))
    strength, value = (_finite(v, _CELL) for v in (strength, value))
    if (
        rates.min() < 0
        or rates.max() > 1
        or strength.min() < 0
        or strength.max() > 1
        or value.min() < -_TOL
        or b.min() < -_TOL
    ):
        raise ValueError(
            "Invalid rates, strength, curvature or negative guaranteed gain"
        )
    post = prior[..., None, :] + drift
    if post.min() < -_TOL or post.max() > 1 + _TOL:
        raise ValueError("Drift would leave the probability range")
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    prob = exp / exp.sum(axis=1, keepdims=True)
    first = prob @ HYP
    reference = np.stack([np.delete(first, i, axis=1) for i in range(4)], axis=1)
    linear, quadratic, savings = _enumerate(prob, prior, drift, rates, strength)
    worst = savings.min(axis=0)
    if worst.min() < -_TOL:
        raise ValueError("Negative worst-case savings")
    # If either endpoint is identically zero, zero is the earliest maximizer.
    flat = ((linear == 0) & (quadratic == 0)).any(axis=0)
    if (flat & (strength != 0)).any():
        raise ValueError("A flat guarantee must use the smallest optimal strength")
    upper = _upper_bound(linear, quadratic, strength)
    error = float(
        max(
            np.max(abs(prior - reference)),
            np.max(abs(linear - a)),
            np.max(abs(quadratic - b)),
            np.max(abs(worst - value)),
            np.max(abs(upper - worst)),
        )
    )
    if not np.isfinite(error) or error > _TOL:
        raise ValueError(f"Allocation audit or optimality gap {error:.17g}")
    return error
