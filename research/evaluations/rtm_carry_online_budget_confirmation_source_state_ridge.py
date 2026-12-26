"""R5661. Fit a centered risk readout from matched historical checks."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_direction as direction

WIDTH = 8
PENALTY = 16.0
FLOOR = 1e-8


def _matrix(values, shape):
    x = np.asarray(values)
    if x.shape != shape or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite real matrix of shape {shape}")
    return x.astype(np.float64, copy=False)


def fit(features, pairs, fitted):
    """Return eight original-unit weights and an offset per repeat.

    Only sampled rows contribute to scaling. The offset expresses a fixed
    probability of one half at the sample mean in the original coordinates.
    """
    features = _matrix(features, (direction.ROWS, WIDTH))
    rows, z = direction._responses(pairs, fitted)
    x = features[rows]
    # A mean of repeated floating-point values can differ from that value.
    # Remove such columns before centering so their coefficients are exactly zero.
    constant = (x == x[:, :1]).all(1)
    x = np.where(constant[:, None, :], 0.0, x)
    mean = x.mean(1)
    scale = np.maximum(x.std(axis=1, ddof=0), FLOOR) * np.sqrt(WIDTH)
    design = (x - mean[:, None, :]) / scale[:, None, :]
    target = z - z.mean(1, keepdims=True)
    target[(z == z[:, :1]).all(1)] = 0
    xt = design.transpose(0, 2, 1)
    gram = xt @ design + PENALTY * np.eye(WIDTH)
    w = np.linalg.solve(gram, xt @ target[..., None])[..., 0] / scale
    w[constant] = 0
    offset = 0.5 - (w * mean).sum(1)
    theta = np.column_stack((w, offset))
    if not np.isfinite(theta).all():
        raise ArithmeticError("Nonfinite centered risk readout")
    return theta


def predict(features, theta):
    """Apply each fitted readout to all grid rows, then clip to probabilities."""
    x = _matrix(features, (direction.ROWS, WIDTH))
    theta = _matrix(theta, (direction.REPEATS, WIDTH + 1))
    forecast = theta[:, :WIDTH] @ x.T + theta[:, WIDTH:]
    if not np.isfinite(forecast).all():
        raise ArithmeticError("Nonfinite risk prediction")
    return np.clip(forecast, 0, 1)
