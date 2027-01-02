"""Frozen single-site writes and direct controls at a later unedited readout."""

import numpy as np
from rtm_repair_memodaydory_site_fit import predict


def _finite(value):
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite readout or displacement")
    return value


def _states(x):
    if (
        not isinstance(x, np.ndarray)
        or x.ndim != 2
        or x.shape[0] != 8
        or x.shape[1] < 1
        or x.dtype not in (np.float32, np.float64)
    ):
        raise ValueError("Expected eight FP32 or FP64 endpoints")
    return _finite(x.astype(np.float64, copy=False))


def _vector(x, size):
    if (
        not isinstance(x, np.ndarray)
        or x.shape != (size,)
        or x.dtype != np.float64
        or size < 1
    ):
        raise ValueError("Expected a matching FP64 vector")
    return _finite(x)


def _length(x):
    # Match site_toy's norm for ordinary rows. Reject range loss instead of
    # silently turning a nonzero row into an inactive one.
    with np.errstate(over="ignore", under="ignore"):
        length = _finite(np.linalg.norm(x, axis=None if x.ndim == 1 else -1))
    if np.any((length < np.sqrt(np.finfo(float).tiny)) & np.any(x != 0, axis=-1)):
        raise ValueError("Degenerate norm")
    return length


def unit(w):
    """Normalize the learned direction, preserving a zero fit as a bypass."""
    if not isinstance(w, np.ndarray) or w.ndim != 1:
        raise ValueError("Expected a direction vector")
    _vector(w, len(w))
    return w / (_length(w) or 1.0)


def amplitude(h, w, r):
    """Move only the strictly weaker endpoint using the partner's prediction."""
    x = _states(h)
    with np.errstate(over="ignore", invalid="ignore"):
        answer, relation = predict(x[None], w, r)
    pair = _finite(answer).reshape(4, 2)
    cap = 0.05 * _length(x).reshape(4, 2).min(axis=1)
    strength = cap * _finite(relation)[0].clip(-1, 1)
    other = pair[:, ::-1]
    return np.where(
        abs(pair) < abs(other), np.sign(other) * strength[:, None], 0.0
    ).ravel()


def _read(g, b):
    x = _states(g)
    _vector(b, x.shape[1])
    length = _length(x)
    if (length == 0).any():
        raise ValueError("Cannot read a zero state")
    # Use the same scale-first unit rows as the training heads.
    scaled = x / np.max(np.abs(x), axis=1, keepdims=True)
    u = scaled / np.linalg.norm(scaled, axis=1, keepdims=True)
    with np.errstate(over="ignore", invalid="ignore"):
        return _finite(u @ b), u, length


def score(g, b):
    """Baseline signed scores for the later site's unchanged states."""
    return _read(g, b)[0]


def _terms(g, b, amp, v):
    base, u, norm = _read(g, b)
    _vector(amp, 8)
    _vector(v, u.shape[1])
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        t = _finite(amp / norm)
        uv = _finite(u @ v)
        vb = _finite(v @ b)
        size2 = _finite(t * t * (v @ v))
        length2 = _finite(1.0 + 2.0 * t * uv + size2)
    # When the computed squared norm is at the dot-product error scale, the
    # displaced direction is numerically ambiguous. Reject both controls.
    floor = 64 * np.finfo(float).eps * u.shape[1] * (1.0 + size2)
    if (length2 <= floor).any():
        raise ValueError("Near cancellation in the displaced readout")
    return base, t, uv, vb, length2


def projected(g, b, amp, v):
    """Exact normalized read via scalar products at the later site, in real arithmetic."""
    base, t, _, vb, length2 = _terms(g, b, amp, v)
    with np.errstate(over="ignore", invalid="ignore"):
        result = (base + t * vb) / np.sqrt(length2)
    return _finite(np.where(amp == 0, base, result))


def tangent(g, b, amp, v):
    """First-order Taylor score at zero displacement, including the baseline."""
    base, t, uv, vb, _ = _terms(g, b, amp, v)
    with np.errstate(over="ignore", invalid="ignore"):
        result = base + t * (vb - base * uv)
    return _finite(np.where(amp == 0, base, result))
