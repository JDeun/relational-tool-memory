"""Guess a missing block increment from one state and a residual pair signal."""

import numpy as np
from rtm_repair_memodaydory_site_fit import _features, _labels, _ridge, _unit


def _multi(x, t):
    a = x.reshape(-1, x.shape[-1])
    b = t.reshape(len(a), -1)
    return a.T @ np.linalg.solve(a @ a.T + np.eye(len(a)), b)


def orthogonal(unit, q):
    if unit.ndim != 3 or unit.shape[1] != 8 or q.shape != (*unit.shape[:1], 4):
        raise ValueError("Expected a score for each adjacent pair")
    other = unit[:, np.arange(8) ^ 1]
    dot = (unit * other).sum(axis=-1, keepdims=True)
    return (other - dot * unit) * np.clip(q, -1, 1).repeat(2, axis=1)[:, :, None]


def train(h, k, z, y):
    if (
        h.ndim != 3
        or h.shape[:2] != (8, 8)
        or h.shape != k.shape
        or h.shape != z.shape
        or any(not np.isfinite(x).all() for x in (h, k, z))
    ):
        raise ValueError("Require aligned finite train states")
    x, pair = _features(h)
    labels, same = _labels(y, h.shape[:2])
    scale = np.linalg.norm(h.astype(float), axis=2, keepdims=True)
    if (scale <= 0).any():
        raise ValueError("Zero-length source")
    t = (k.astype(float) - h.astype(float)) / scale
    own = _multi(x, t)
    q = np.empty((8, 4))
    for i in range(8):
        keep = np.arange(8) != i
        q[i] = pair[i] @ _ridge(pair[keep], same[keep])
    signed = orthogonal(x, q)
    extra = _multi(signed, t - x @ own)
    return {
        "D": own,
        "R": extra,
        "q": q,
        "relation": _ridge(pair, same),
        "direction": _ridge(_unit(z.astype(float)), labels),
    }


def clip(x, cap):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x * (cap / np.maximum(norm, cap))


def estimate(h, fit):
    source = h.astype(float)
    norm = np.linalg.norm(source, axis=1, keepdims=True)
    if not np.isfinite(source).all() or not (norm > 0).all():
        raise ValueError("Unexpected source")
    x, pair = _features(h[None])
    q = pair @ fit["relation"]
    p = orthogonal(x, q)
    own = norm * clip(x[0] @ fit["D"], 0.5)
    extra = norm * clip(p[0] @ fit["R"], 0.05)
    return own, extra, q[0]
