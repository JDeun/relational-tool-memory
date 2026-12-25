"""Held-out first derivatives at zero strength, with frozen readouts."""

import math

import numpy as np


def _check(x, shape, dtype, name):
    if (
        type(x) is not np.ndarray
        or x.shape != shape
        or x.dtype != dtype
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Expected finite {dtype} {name} of shape {shape}")


def _disagreement(write, proxy):
    """Errors in signed margin slopes on active held-out rows, before loss weights."""
    difference = proxy - write
    scale = float(np.max(abs(difference), initial=0))
    scaled = difference / scale if scale else difference
    n = max(len(difference), 1)
    return {
        "meanError": scale * (math.fsum(scaled) / n),
        "mae": scale * (math.fsum(abs(scaled)) / n),
        "rmse": scale * math.sqrt(math.fsum(scaled**2) / n),
        "maxAbsError": scale,
        "signDisagreements": int((np.sign(write) != np.sign(proxy)).sum()),
        "opposite": int(((write < 0) & (proxy > 0) | (write > 0) & (proxy < 0)).sum()),
    }


def heldout(gradient, margin, yes, a, mask, vectors, means, direct, h):
    """Evaluate one fold without fitting or making finite-strength predictions.

    The caller supplies coefficients fit without the held-out situation. For a
    signed margin slope s, the loss derivative is (sigmoid(m) - y) * s. Sum
    over the held-out rows. Inactive rows contribute exactly zero.
    """
    if type(h) is not np.ndarray or h.ndim != 2 or not h.shape[1]:
        raise ValueError("Expected a positive hidden width")
    d = h.shape[1]
    if type(means) is np.float32:
        means = np.asarray(means)
    for x, shape, dtype, name in (
        (h, (64, d), np.float32, "h"),
        (gradient, (64, d), np.float32, "gradient"),
        (margin, (64,), np.float32, "margin"),
        (yes, (64,), np.bool_, "yes"),
        (a, (64,), np.float64, "a"),
        (mask, (64,), np.bool_, "mask"),
        (vectors, (d,), np.float32, "vectors"),
        (means, (), np.float32, "means"),
        (direct, (d,), np.float32, "direct"),
    ):
        _check(x, shape, dtype, name)
    v = vectors.astype(np.float64)
    if not mask.any() or abs(np.linalg.norm(v) - 1) > 2e-7:
        raise ValueError("Expected a nonempty holdout and a unit direction")
    keep = mask & (a != 0)
    x = h[keep].astype(np.float64)
    unit = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    target = yes[keep]
    m = margin[keep].astype(np.float64)
    # Use -sigmoid(-m) for positive answers to retain small derivatives even
    # when sigmoid(m) would round to 1. Both branches exponentiate a nonpositive value.
    wrong = np.where(target, -m, m)
    with np.errstate(under="ignore"):
        tail = np.exp(-abs(wrong))
    prob = np.where(wrong >= 0, 1, tail) / (1 + tail)
    residual = np.where(target, -prob, prob)
    try:
        with np.errstate(over="raise", invalid="raise"):
            strength = a[keep]
            write = strength * (gradient[keep].astype(np.float64) @ v)
            estimates = {
                "average": strength * float(means),
                "proxy": strength * (unit @ direct.astype(np.float64)),
            }
            derivatives = {
                k: math.fsum(residual * value)
                for k, value in {"write": write, **estimates}.items()
            }
            derivatives["reverse"] = -derivatives["write"]
            derivatives["zero"] = 0.0
            change = {k: _disagreement(write, value) for k, value in estimates.items()}
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("Unrepresentable held-out slope") from exc
    return {
        "rows": int(mask.sum()),
        "active": int(keep.sum()),
        "derivatives": derivatives,
        "change": change,
    }
