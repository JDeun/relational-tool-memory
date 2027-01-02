"""Predict the log RMS of the next residual change from the preceding layer."""

import numpy as np

EPSILON = 1e-8
RIDGE = 0.1


def _finite(values):
    if np.iscomplexobj(values):
        raise ValueError("expected real values")
    data = np.asarray(values, dtype=np.float64)
    if not np.isfinite(data).all():
        raise ValueError("expected finite values")
    return data


def _columns(x):
    data = _finite(x)
    if data.ndim != 2 or data.shape[1] != 6:
        raise ValueError("expected six columns")
    if (data[:, :4] < 0).any() or (data[:, 2:4] > 1).any():
        raise ValueError("invalid RMS or relative distance")
    flags = data[:, 4:]
    if not ((flags == 0) | (flags == 1)).all() or (flags[:, 1] > flags[:, 0]).any():
        raise ValueError("edited-tool membership must be a subset of request lines")
    return data.T


def _features(x, linked, reverse=False):
    delta, old, a, b, request, related = _columns(x)
    d = np.log(delta + EPSILON)
    h = np.log(old + EPSILON)
    columns = [np.ones_like(d), d, h, a, b, request, d * request]
    if linked:
        if reverse:
            related = request - related
        columns.extend((related, d * related))
    return np.column_stack(columns)


def fit(x, y, linked=True):
    """Fit a ridge predictor on calibration rows only. Leave the intercept free."""
    design = _features(x, linked)
    target = _finite(y)
    if not len(design) or target.shape != (len(design),) or (target < 0).any():
        raise ValueError("expected one nonnegative target per calibration row")
    penalty = RIDGE * np.eye(design.shape[1], dtype=np.float64)
    penalty[0, 0] = 0.0
    gram = design.T @ design + penalty
    rhs = design.T @ np.log(target + EPSILON)
    return _finite(np.linalg.solve(gram, rhs))


def _coefficients(coef, width):
    data = _finite(coef)
    if data.shape != (width,):
        raise ValueError("coefficient count does not match feature count")
    return data


def score(x, coef, linked=True, reverse=False):
    """Use a fixed summation order so batch layout cannot reorder close scores."""
    design = _features(x, linked, reverse)
    weights = _coefficients(coef, design.shape[1])
    with np.errstate(over="ignore", invalid="ignore"):
        totals = np.add.accumulate(design * weights, axis=1)
    return _finite(totals[:, -1])


def equivalent(x, coef):
    """Evaluate the linked expression directly from the six input columns."""
    delta, old, a, b, request, related = _columns(x)
    c = _coefficients(coef, 9)
    change = np.log(delta + EPSILON)
    with np.errstate(over="ignore", invalid="ignore"):
        value = np.full(len(delta), c[0], dtype=np.float64)
        value += change * c[1]
        value += np.log(old + EPSILON) * c[2]
        value += a * c[3]
        value += b * c[4]
        value += request * c[5]
        value += (change * request) * c[6]
        value += related * c[7]
        value += (change * related) * c[8]
    return _finite(value)
