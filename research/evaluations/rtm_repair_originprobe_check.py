"""Replay the answer-direction correction from neutral pre-write states."""

import numpy as np
from rtm_repair_reliant_audit import _normalize, _routes
from rtm_repair_reweigh_check import _ORIENTATIONS
from rtm_repair_reweigh_check import read as base_read


def _projection(answer, axis, dim):
    answer, axis = np.asarray(answer), np.asarray(axis)
    if answer.shape != (128, 2, dim) or answer.dtype != np.float32:
        raise ValueError("Expected FP32 answer states for both displays")
    if (
        axis.shape != (dim,)
        or axis.dtype != np.float64
        or not np.isclose(np.linalg.norm(axis), 1, atol=1e-10, rtol=0)
    ):
        raise ValueError("Expected a unit FP64 answer direction")
    return (_normalize(answer.astype(float)) @ axis) / 0.02


def read(data, hidden, answer, axis):
    """Reconstruct 23 phases without using the correct answer or observed logits."""
    _, receipt = _routes(data)
    d, part, case, labels = base_read(data, hidden)
    source = [0, 1, 2, 3, 4] + [5, 6, 7, 8] * 4 + [13, 14]
    d, part, case, labels = (x[source] for x in (d, part, case, labels))
    rows = np.tile(receipt, (23, 1, 1))
    rows[1:21] *= np.tile(_ORIENTATIONS, (5, 2))[:, None]
    rows[21, 4:6] *= -1

    proj = _projection(answer, axis, np.shape(hidden)[-1])
    display = np.array([1, -1], np.int8)
    contrast = (proj[:, :1] - proj[:, 1:]) * display / 2
    common = proj.mean(1, keepdims=True)
    signal = d[..., None] * display + case * (1 - abs(d[..., None]))
    signal[0] = 0
    signal[9:13] -= contrast
    signal[13:17] -= common
    signal[17:21] += contrast
    signal[21:] -= contrast
    np.clip(signal[9:], -1, 1, out=signal[9:])
    return {
        "drop": d,
        "labels": labels,
        "receipt": rows.reshape(23, 64),
        "part": part,
        "case": case[..., None],
        "signal": signal[..., None],
        "proj": np.broadcast_to(proj[None, ..., None], (23, 128, 2, 1)),
    }
