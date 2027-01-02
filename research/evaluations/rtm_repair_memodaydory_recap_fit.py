"""Class-balanced dual ridge with a whole tool excluded at each fit."""

import numpy as np
from rtm_repair_memodaydory_site_fit import _unit


def balanced(x, y):
    if (
        x.ndim != 2
        or x.dtype != np.float64
        or min(x.shape) < 1
        or not np.isfinite(x).all()
        or y.shape != (len(x),)
        or y.dtype != np.bool_
    ):
        raise ValueError("Invalid balanced regression")
    n = len(x)
    positive = int(y.sum())
    if positive in (0, n):
        return np.zeros(x.shape[1], dtype=np.float64)
    scale = np.sqrt(n / (2 * np.where(y, positive, n - positive)))
    features = x * scale[:, None]
    signed = np.where(y, scale, -scale)
    return features.T @ np.linalg.solve(features @ features.T + np.eye(n), signed)


def fold(h, y, index):
    if (
        h.ndim != 3
        or h.shape[:2] != (8, 16)
        or h.dtype != np.float32
        or not h.shape[-1]
        or not np.isfinite(h).all()
        or y.dtype != np.bool_
        or y.shape != (8, 16)
        or type(index) is not int
        or index not in range(8)
    ):
        raise ValueError("Expected eight tools, each with two inputs and eight rows")
    keep = np.arange(8) != index
    d = h.shape[-1]
    x = _unit(h.astype(float))
    a, b = x[:, ::2], x[:, 1::2]
    pair = np.concatenate((abs(a - b), a * b), axis=-1)
    same = y[:, ::2] == y[:, 1::2]
    w = balanced(x[keep].reshape(-1, d), y[keep].ravel())
    r = balanced(pair[keep].reshape(-1, 2 * d), same[keep].ravel())
    return {"w": w, "r": r, "individual": x[index] @ w, "relation": pair[index] @ r}
