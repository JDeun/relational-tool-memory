"""Estimate the value of a second view using only first-view inputs at inference."""

import numpy as np

_READERS = (3, 11)
_CALIBRATION = 128


def _array(values, shape, key):
    x = np.asarray(values)
    if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError(f"Expected finite floating-point {key} of shape {shape}")
    return x.astype(np.float64, copy=False)


def _inputs(h, final, first):
    shape = np.shape(h)
    if len(shape) != 2 or min(shape) == 0:
        raise ValueError("Expected nonempty first-view activation matrices")
    return (
        _array(h, shape, "hidden states"),
        _array(final, shape, "final states"),
        _array(first, (*_READERS, shape[0]), "first margins"),
    )


def _unit(rows):
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    # At the calibration mean there is no direction.
    return np.divide(rows, lengths, out=np.zeros_like(rows), where=lengths > 0)


def _features(h, final, center):
    return np.hstack((_unit(h - center[0]), _unit(final - center[1]))) / np.sqrt(2)


def _phi(x, margin):
    s = np.where(margin >= 0, 1.0, -1.0)
    t = np.tanh(margin)
    return np.column_stack((x, s[:, None] * x, s, np.abs(t), t))


def fit(h, final, first, dual, signs):
    """Fit separate ridge estimates of net improvement and first-view error."""
    h, final, first = _inputs(h, final, first)
    dual = _array(dual, first.shape, "second margins")
    signs = np.asarray(signs)
    if (
        len(h) != _CALIBRATION
        or signs.shape != (_CALIBRATION,)
        or signs.dtype != np.int64
        or not np.isin(signs, (-1, 1)).all()
    ):
        raise ValueError("Expected 128 calibration notices with signed int64 labels")
    center = np.stack((h.mean(0), final.mean(0)))
    x = _features(h, final, center)
    first_correct = ((first >= 0) == (signs > 0)).astype(np.float64)
    dual_correct = (dual >= 0) == (signs > 0)
    target = np.stack((dual_correct - first_correct, 1 - first_correct), axis=-1)
    weight = np.empty((*_READERS, 4 * h.shape[1] + 3, 2))
    bias = np.empty((*_READERS, 2))
    identity = np.eye(_CALIBRATION)
    for i in np.ndindex(_READERS):
        # Materialize one reader at a time, solving a 128-row dual system.
        a = _phi(x, first[i])
        mean = a.mean(0)
        a -= mean
        y = target[i]
        intercept = y.mean(0)
        coef = np.linalg.solve(a @ a.T + identity, y - intercept)
        weight[i] = a.T @ coef
        bias[i] = intercept - mean @ weight[i]
    return {"center": center, "weight": weight, "bias": bias, "target": target}


def predict(h, final, first, model):
    """Return unbounded allocation scores in gain, error order for each reader."""
    h, final, first = _inputs(h, final, first)
    n, width = h.shape
    center = _array(model["center"], (2, width), "center")
    weight = _array(model["weight"], (*_READERS, 4 * width + 3, 2), "weight")
    bias = _array(model["bias"], (*_READERS, 2), "bias")
    x = _features(h, final, center)
    out = np.empty((*_READERS, n, 2))
    for i in np.ndindex(_READERS):
        out[i] = _phi(x, first[i]) @ weight[i] + bias[i]
    return out
