"""Layer 27 write proposal from the two endpoint reads and paired history only."""

import numpy as np


def _unit(x):
    scale = np.max(np.abs(x), axis=-1, keepdims=True)
    scaled = x / np.where(scale == 0, 1.0, scale)
    length = np.linalg.norm(scaled, axis=-1, keepdims=True)
    return scaled / np.where(length == 0, 1.0, length)


def _shrink(x, scale):
    if scale == 0:
        return np.zeros_like(x)
    return x / np.hypot(x, scale)


def _direction(weights):
    e, f = _unit(weights[1:3])
    v = f - e * (e @ f)
    v -= e * (e @ v)
    if np.linalg.norm(v) <= 1e-12:
        return np.zeros_like(v)
    return _unit(v)


def _validate(early, source, history, params):
    if (
        any(
            not isinstance(h, np.ndarray)
            or h.dtype != np.float32
            or h.ndim != 2
            or h.shape[0] != 8
            or not h.shape[1]
            or not np.isfinite(h).all()
            for h in (early, source)
        )
        or early.shape != source.shape
    ):
        raise ValueError("Expected two finite FP32 batches of eight equal-width rows")
    if (
        not isinstance(history, np.ndarray)
        or history.dtype != np.int8
        or history.shape not in ((4, 0, 2), (4, 1, 2), (4, 2, 2))
        or not np.isin(history, (-1, 1)).all()
    ):
        raise ValueError("Expected up to two signed observations per setting and pair")
    d = source.shape[1]
    widths = {
        "individual": d,
        "relation": 2 * d,
        "common": d,
        "difference": d,
        "scales": 2,
    }
    if (
        not isinstance(params, dict)
        or params.keys() != widths.keys()
        or any(
            not isinstance(params[k], np.ndarray)
            or params[k].shape != (4, width)
            or params[k].dtype != np.float64
            or not np.isfinite(params[k]).all()
            for k, width in widths.items()
        )
        or (params["scales"] < 0).any()
    ):
        raise ValueError("Expected four FP64 readout sets with nonnegative scales")


def propose(early, source, history, params):
    """Use physical pair order for both states and the last axis of history."""
    _validate(early, source, history, params)
    w, scales = params["individual"], params["scales"]
    h = source.astype(np.float64)
    x, z = _unit(early.astype(np.float64)), _unit(h)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        u = 0.5 * (_shrink(x @ w[0], scales[0, 0]) + _shrink(z @ w[1], scales[1, 0]))
        left, right = z[::2], z[1::2]
        pairs = np.concatenate((abs(left - right), left * right), axis=1)
        q = _shrink(pairs @ params["relation"][1], scales[1, 1])
        if history.shape[1]:
            a = history.mean(axis=1).reshape(8)
            c = (history[:, :, 0] * history[:, :, 1]).mean(axis=1)
            trust = np.where(c * q < 0, 0.0, np.where(c == 0, 0.5, 1.0))
        else:
            a, c, trust = np.zeros(8), np.zeros(4), np.zeros(4)
        partner = np.arange(8) ^ 1
        message = (1 - abs(u)) * (trust * q).repeat(2) * (u[partner] + a[partner]) / 2
        direction = _direction(w)
        cap = 0.05 * np.linalg.norm(h, axis=1).reshape(4, 2).min(axis=1).repeat(2)
        delta = ((cap * message)[:, None] * direction).astype(np.float32)
        delta[delta == 0] = 0.0
    return {
        "u": u,
        "q": q,
        "c": c,
        "a": a,
        "trust": trust,
        "message": message,
        "direction": direction,
        "delta": delta,
    }
