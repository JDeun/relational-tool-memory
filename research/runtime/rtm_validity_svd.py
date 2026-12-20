"""Weighted ridge heads with an unpenalized intercept and a shared SVD."""

import numpy as np


def fit(x, weight, y, penalties):
    x, weight, y = (np.asarray(a, dtype=float) for a in (x, weight, y))
    if (
        x.ndim != 2
        or not x.shape[1]
        or len(y.shape) != 1
        or y.shape != weight.shape
        or len(x) != len(y)
        or not len(x)
        or (weight < 0).any()
        or not all(np.isfinite(z).all() for z in (x, weight, y))
        or not np.isclose(weight.sum(), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Expected a finite design and normalized nonnegative weights")
    total = weight.sum()
    mean = weight @ x / total
    uniform = (x == x[0]).all(0)
    mean[uniform] = x[0, uniform]
    xc = x - mean
    scale = float(np.sqrt(weight @ (xc**2).sum(1) / total)) or 1.0
    design = xc / scale
    offset = float(weight @ y / total)
    # Remove even roundoff in the design mean before eliminating the intercept.
    shift = weight @ design / total
    root = np.sqrt(weight)
    u, d, vt = np.linalg.svd(root[:, None] * (design - shift), full_matrices=False)
    b = u.T @ (root * (y - offset))
    for penalty in penalties:
        if not np.isfinite(penalty) or penalty <= 0:
            raise ValueError("Expected a positive regularizer")
        coef = vt.T @ ((d / (d * d + penalty)) * b)
        intercept = float(offset - shift @ coef)
        residual = weight * (intercept + design @ coef - y)
        error = 2 * max(
            abs(float(residual.sum())),
            float(abs(design.T @ residual + penalty * coef).max()),
        )
        if not np.isfinite(error) or error >= 1e-8:
            raise ArithmeticError("Failed stationarity check")
        yield {
            "penalty": penalty,
            "mean": mean.tolist(),
            "scale": scale,
            "intercept": intercept,
            "coefficients": coef.tolist(),
            "singular": d.tolist(),
            "shrink": (d * d / (d * d + penalty)).tolist(),
            "stationarity": error,
        }


def predict(x, head):
    z = (np.asarray(x) - head["mean"]) / head["scale"]
    return np.clip(head["intercept"] + z @ head["coefficients"], 0, 1)
