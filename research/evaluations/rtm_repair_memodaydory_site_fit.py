"""Scenario-held-out linear heads for one intervention site, training data only."""

import numpy as np


def _unit(x):
    # Scaling first protects both subnormal and near-maximum finite FP64 inputs.
    scale = np.max(np.abs(x), axis=-1, keepdims=True)
    scaled = x / np.where(scale == 0, 1.0, scale)
    norm = np.linalg.norm(scaled, axis=-1, keepdims=True)
    return scaled / np.where(norm == 0, 1.0, norm)


def _features(x):
    if (
        not isinstance(x, np.ndarray)
        or x.ndim != 3
        or x.shape[1] != 8
        or min(x.shape) < 1
        or x.dtype not in (np.float32, np.float64)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite FP32 or FP64 states [scenarios, 8, width]")
    unit = _unit(x.astype(np.float64, copy=False))
    left, right = unit[:, ::2], unit[:, 1::2]
    pair = np.concatenate((np.abs(left - right), left * right), axis=-1)
    return unit, pair


def _labels(yes, shape):
    if not isinstance(yes, np.ndarray) or yes.shape != shape or yes.dtype != np.bool_:
        raise ValueError("Expected one Boolean outcome per endpoint")
    same = yes[:, ::2] == yes[:, 1::2]
    return np.where(yes, 1.0, -1.0), np.where(same, 1.0, -1.0)


def _ridge(features, labels):
    """Dual ridge, unit regularization, no intercept or scenario intercepts."""
    x = features.reshape(-1, features.shape[-1])
    y = labels.ravel()
    # Avoid normalizing roundoff into a spurious direction for balanced copies.
    if np.array_equal(x[y > 0].sum(axis=0), x[y < 0].sum(axis=0)):
        return np.zeros(x.shape[1], dtype=np.float64)
    return x.T @ np.linalg.solve(x @ x.T + np.eye(len(x)), y)


def fit(x, yes):
    """Fit on all supplied scenarios. Return raw weights of widths d and 2d."""
    unit, pair = _features(x)
    individual, same = _labels(yes, x.shape[:2])
    return _ridge(unit, individual), _ridge(pair, same)


def predict(x, answer_coef, relation_coef):
    """Return individual and adjacent-pair scores using states alone."""
    unit, pair = _features(x)
    for weight, width in (
        (answer_coef, unit.shape[-1]),
        (relation_coef, pair.shape[-1]),
    ):
        if (
            not isinstance(weight, np.ndarray)
            or weight.shape != (width,)
            or weight.dtype != np.float64
            or not np.isfinite(weight).all()
        ):
            raise ValueError(f"Expected finite FP64 weights of width {width}")
    return unit @ answer_coef, pair @ relation_coef


def crossfit(h, yes):
    """Hold out all eight rows together. Return [n,8], [n,4], [n,d] in FP64."""
    unit, pair = _features(h)
    individual, same = _labels(yes, h.shape[:2])
    n, _, d = h.shape
    if n < 2:
        raise ValueError("Cross-fitting requires at least two scenarios")
    answer = np.empty((n, 8), dtype=np.float64)
    relation = np.empty((n, 4), dtype=np.float64)
    weights = np.empty((n, d), dtype=np.float64)
    for i in range(n):
        keep = np.arange(n) != i
        weights[i] = _ridge(unit[keep], individual[keep])
        pair_weight = _ridge(pair[keep], same[keep])
        answer[i] = unit[i] @ weights[i]
        relation[i] = pair[i] @ pair_weight
    return answer, relation, _unit(weights)
