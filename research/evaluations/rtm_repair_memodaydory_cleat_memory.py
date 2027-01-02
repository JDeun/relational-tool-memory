"""Infer CLEAT role, polarity and uncertainty from paired intervention logs.

Settings are ordered 00, 01, 10, 11. The two calls in each pair are a
primary observation and its instrument, with their epoch order preserved.
"""

from copy import deepcopy

import numpy as np

_SLOTS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int64)


def changes(calls):
    """Collapse trailing [epoch, baseline/A/B] axes to a cause-switch bit."""
    x = np.asarray(calls)
    if (
        x.shape[-2:] != (2, 3)
        or x.dtype.kind not in "iu"
        or not np.isin(x, (0, 1)).all()
    ):
        raise ValueError("Expected two epochs of three binary calls")
    changed = x[..., 1:] != x[..., :1]
    if not (changed.sum(axis=-1) == 1).all():
        raise ValueError("Exactly one intervention must affect the baseline")
    return np.asarray(changed[..., 0, 0] ^ changed[..., 1, 0], dtype=np.int64)


def _calibration(history):
    raw = np.asarray(history["calibration"])
    if (
        raw.ndim != 6
        or raw.shape[1] != 4
        or raw.shape[3:] != (2, 2, 3)
        or min(raw.shape[:3]) == 0
    ):
        raise ValueError("Expected paired observations at all four settings")
    return changes(raw)


def unpaired(history):
    """Check both marginals separately in every context and setting."""
    pairs = _calibration(history)
    return bool((2 * pairs.sum(axis=2) == pairs.shape[2]).all())


def select(history):
    """Return one int64 role, signed polarity and weak bit per context."""
    pairs = _calibration(history)
    paired = pairs[..., 0] ^ pairs[..., 1]
    # Use the full paired records, including contradictory observations.
    signed = (2 * paired - 1).sum(axis=2)
    correlation = signed @ (2 * _SLOTS - 1)
    magnitude = np.abs(correlation)
    if np.any(magnitude[:, 0] == magnitude[:, 1]) or np.any(magnitude.max(axis=1) == 0):
        raise ValueError("Paired evidence does not identify a unique nonzero role")
    role = magnitude.argmax(axis=1).astype(np.int64)
    sign = np.sign(correlation[np.arange(len(role)), role]).astype(np.int64)

    raw = np.asarray(history["audit"])
    if (
        raw.ndim != 5
        or raw.shape[0] != len(role)
        or raw.shape[1] == 0
        or raw.shape[2:] != (2, 2, 3)
    ):
        raise ValueError("Expected paired audit calls for each context")
    audit = changes(raw)
    # With both settings zero, undoing the polarity isolates the latent bit.
    inferred = audit[..., 0] ^ (sign[:, None] < 0)
    mismatches = inferred != audit[..., 1]
    weak = (inferred.sum(axis=1) > mismatches.sum(axis=1)).astype(np.int64)
    return role, sign, weak


def _replace(history, t, operation):
    calibration = np.asarray(history["calibration"])
    if (
        not isinstance(t, (int, np.integer))
        or isinstance(t, bool)
        or not 0 <= t < len(calibration)
    ):
        raise IndexError("Invalid context")
    out = deepcopy(history)
    for name in (
        ("calibration", "audit") if operation == "reverse" else ("calibration",)
    ):
        block = np.array(history[name][t], copy=True)
        if operation == "reverse":
            # Primary only, after epoch only. Swap the A/B calls, leaving
            # the baseline and the full instrument observation untouched.
            block[..., 0, 1, 1:] = block[..., 0, 1, 1:][..., ::-1].copy()
        else:
            block[[1, 2]] = block[[2, 1]]
        out[name][t] = block if isinstance(out[name], np.ndarray) else block.tolist()
    return out


def reverse(history, t):
    """Reverse polarity in context t, retaining contradictions and audit noise."""
    return _replace(history, t, "reverse")


def reroute(history, t):
    """Exchange the two mixed settings, preserving 00, 11 and the audit."""
    return _replace(history, t, "reroute")
