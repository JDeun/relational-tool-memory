"""R7317. Recover late writes directly from neutral markers and pooled spans."""

import numpy as np
from rtm_repair_reliant_audit import _routes
from rtm_repair_reweigh_check import _ORIENTATIONS
from rtm_repair_reweigh_check import read as base_read

_DISPLAY = np.array([1, -1], np.int8)


def _unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not (np.isfinite(norm) & (norm > 1e-12)).all():
        raise ValueError("Missing or degenerate span direction")
    return x / norm


def _project(history, query):
    """Each column compares both outcomes of one historical input."""
    left, right = np.split(history, 2, axis=2)
    diff = left - right
    scale = np.square(diff).sum(-1)
    num = ((2 * query - left - right) * diff).sum(-1)
    return np.divide(num, scale, out=np.zeros_like(num), where=scale > 4e-12).clip(
        -1, 1
    )


def _evidence(pooled, order, dim):
    pooled = np.asarray(pooled)
    if pooled.shape != (128, 2, 5, 2, dim) or pooled.dtype != np.float32:
        raise ValueError("Expected paired FP32 input and output spans")
    normalized = _unit(pooled.astype(float))
    index = np.argsort(order)[:, None, :, None, None]
    past = np.take_along_axis(normalized[:, :, :4], index, axis=2)
    inputs, outputs = past[..., 0, :], past[..., 1, :]
    # Canonical rows 0 and 2 share one input, rows 1 and 3 the other.
    means = (inputs[:, :, :2] + inputs[:, :, 2:]) / 2
    query = normalized[:, :, 4:5]
    target = _unit(query[..., 0, :] * query[..., 1, :])

    def paired(indices):
        return _project(_unit(means[:, :, indices] * outputs), target)

    return (
        paired([0, 1, 0, 1]),
        paired([1, 0, 1, 0]),
        _project(outputs, query[..., 1, :]),
    )


def read(data, hidden, pooled):
    """Reconstruct all 23 stages without answer labels or intervened logits."""
    slot, receipt = _routes(data)
    d, part, case, labels = base_read(data, hidden)
    source = [0, 1, 2, 3, 4] + [5, 6, 7, 8] * 4 + [13, 14]
    d, part, case, labels = (x[source] for x in (d, part, case, labels))
    rows = np.tile(receipt, (23, 1, 1))
    rows[1:21] *= np.tile(_ORIENTATIONS, (5, 2))[:, None]
    rows[21, 4:6] *= -1

    paired, swapped, output = _evidence(pooled, data["order"], np.shape(hidden)[-1])
    signs = rows[:, slot, None, :2] * _DISPLAY[:, None]
    learned = paired * signs
    learned[13:17] = swapped * signs[13:17]
    learned[17:21] = output * signs[17:21]
    signal = d[..., None] * _DISPLAY + case * (1 - abs(d[..., None]))
    signal[0] = 0
    extra = learned.mean(-1) * (1 - abs(signal))
    extra[:9] = 0
    signal += extra
    return {
        "drop": d,
        "labels": labels,
        "receipt": rows.reshape(23, 64),
        "part": part,
        "case": case[..., None],
        "learned": learned,
        "extra": extra[..., None],
        "signal": signal[..., None],
    }
