"""Fit one shared write direction and two training-only proxies for its late effect."""

import math

import numpy as np

_EPS = 1e-12


def _array(value, shape, dtype):
    if (
        not isinstance(value, np.ndarray)
        or value.dtype != dtype
        or value.shape != shape
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"Expected finite {np.dtype(dtype)} array of shape {shape}")


def _active(h, gradient, margin, yes, a):
    if not isinstance(h, np.ndarray) or h.ndim != 2 or min(h.shape) < 1:
        raise ValueError("Expected a nonempty matrix of hidden states")
    n = len(h)
    _array(h, h.shape, np.float32)
    _array(gradient, h.shape, np.float32)
    _array(margin, (n,), np.float32)
    _array(yes, (n,), np.bool_)
    _array(a, (n,), np.float64)
    keep = a != 0
    if not keep.any():
        raise ValueError("No active writes")
    return (
        h[keep].astype(np.float64),
        gradient[keep].astype(np.float64),
        margin[keep].astype(np.float64),
        yes[keep],
        a[keep],
    )


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), _EPS)


def _check_direction(length, total):
    # Reject negligible absolute signal and near cancellation relative to the
    # sum of component lengths. Never manufacture a direction from a zero sum.
    if not np.isfinite([length, total]).all() or length <= _EPS * max(1.0, total):
        raise ValueError("Degenerate or nonfinite summed direction")


def fit(h, gradient, margin, yes, a):
    """Use signed amplitudes once for the derivative, never as ridge weights."""
    hidden, grad, m, target, amplitude = _active(h, gradient, margin, yes, a)
    sign = np.where(target, 1.0, -1.0)
    # y - sigmoid(m) = sign * sigmoid(-sign*m), including saturated logits.
    with np.errstate(under="ignore", over="ignore", invalid="ignore"):
        multiplier = amplitude * sign * np.exp(-np.logaddexp(0.0, sign * m))
        direction = multiplier @ grad
        length = np.linalg.norm(direction)
        total = np.abs(multiplier) @ np.linalg.norm(grad, axis=1)
    _check_direction(length, total)
    vector = (direction / length).astype(np.float32)

    # The deployed vector is rounded once, then read back without rescaling.
    slope = grad @ vector.astype(np.float64)
    x = _unit(hidden)
    dual = np.linalg.solve(np.eye(len(x)) + x @ x.T, slope)
    with np.errstate(over="ignore"):
        direct = (x.T @ dual).astype(np.float32)
        mean = np.asarray(slope.mean(), dtype=np.float32)
    if not np.isfinite(direct).all() or not np.isfinite(mean):
        raise ValueError("Proxies outside finite FP32 range")
    return {"vector": vector, "direct": direct, "mean": mean}


def _distance(observed, expected, scale):
    # Allow FP32 storage error plus an FP64 arithmetic floor proportional to
    # the source norm, including the case of a nearly zero ridge solution.
    error = float(np.linalg.norm(observed - expected))
    tolerance = 2e-7 * np.linalg.norm(expected) + _EPS * scale
    if not np.isfinite(error) or error > tolerance:
        raise ValueError("Stored parameters disagree with independent fit")
    return error


def verify(h, gradient, margin, yes, a, params):
    """Check a stored fit independently. Errors and derivatives are in-sample."""
    hidden, grad, m, labels, amplitude = _active(h, gradient, margin, yes, a)
    if not isinstance(params, dict) or set(params) != {"vector", "direct", "mean"}:
        raise ValueError("Expected vector, direct and mean")
    for name, value in params.items():
        _array(value, () if name == "mean" else (h.shape[1],), np.float32)
    v = params["vector"].astype(np.float64)
    w = params["direct"].astype(np.float64)
    mu = float(params["mean"])
    norm = float(np.linalg.norm(v))
    if abs(norm - 1.0) > 2e-7:
        raise ValueError("Write vector is not unit length")

    # Independent derivative of softplus(-s*m), evaluated one row at a time.
    # Use a stable scalar branch and compensated summation across examples.
    signed = [1.0 if y else -1.0 for y in labels]
    factors = []
    for sign, value, scale in zip(signed, m, amplitude, strict=True):
        t = sign * float(value)
        q = math.exp(-abs(t))
        factors.append(float(scale) * sign * ((q if t >= 0 else 1.0) / (1.0 + q)))
    factors = np.asarray(factors)
    with np.errstate(over="ignore", invalid="ignore"):
        terms = factors[:, None] * grad
        total = np.linalg.norm(terms, axis=1).sum()
    if not np.isfinite(total):
        raise ValueError("Nonfinite derivative")
    direction = np.array([math.fsum(column) for column in terms.T])
    length = float(np.linalg.norm(direction))
    _check_direction(length, total)
    vector_error = _distance(v, direction / length, 1.0)

    # Thin SVD solves the primal ridge with penalty one and no intercept.
    x = hidden / np.maximum(np.sqrt((hidden * hidden).sum(axis=1)), _EPS)[:, None]
    slope = (grad * v).sum(axis=1)
    u, singular, vt = np.linalg.svd(x, full_matrices=False)
    reference = vt.T @ ((singular / (1.0 + singular**2)) * (u.T @ slope))
    source = float(np.linalg.norm(slope))
    direct_error = _distance(w, reference, source)
    mean_error = _distance(mu, math.fsum(slope) / len(slope), source)
    proxy = x @ w
    # Derivatives of summed logistic loss at zero write strength. No tail is
    # replayed here. The directional derivative is local, not a finite gain.
    derivative = float(-factors @ slope)
    if derivative >= 0 or not math.isclose(derivative, -length, rel_tol=3e-7):
        raise ValueError("Write is not the fitted descent direction")
    with np.errstate(over="ignore", invalid="ignore"):
        stats = {
            "rows": len(h),
            "activeRows": len(slope),
            "activeFraction": len(slope) / len(h),
            "positiveAmplitudes": int((amplitude > 0).sum()),
            "negativeAmplitudes": int((amplitude < 0).sum()),
            "directionNorm": length,
            "vectorNorm": norm,
            "vectorL2Error": vector_error,
            "directL2Error": direct_error,
            "meanAbsError": mean_error,
            "trainingDerivative": derivative,
            "directDerivative": float(-factors @ proxy),
            "meanDerivative": float(-factors.sum() * mu),
            "slopeRMS": float(np.sqrt(np.mean(slope**2))),
        }
        for name, estimate in (("direct", proxy), ("mean", mu)):
            error = estimate - slope
            stats[name + "SlopeRMSE"] = float(np.sqrt(np.mean(error**2)))
            stats[name + "SlopeMaxAbs"] = float(np.max(np.abs(error)))
            stats[name + "ShiftRMSE"] = float(
                np.sqrt(np.mean((amplitude * error) ** 2))
            )
    if not all(math.isfinite(value) for value in stats.values()):
        raise ValueError("Nonfinite diagnostics")
    return stats
