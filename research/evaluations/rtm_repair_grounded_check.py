"""R7305. Independent diagonal contrast fit and two-depth write replay."""

import numpy as np
from rtm_repair_reliant_audit import _normalize, _read, _routes
from rtm_repair_reweigh_check import _ORIENTATIONS
from rtm_repair_reweigh_check import read as base_read

_DISPLAY = np.array([1, -1], np.int8)


def _contrast(hidden, order):
    """Recover unsigned features before applying a display or receipt polarity."""
    hidden = np.asarray(hidden)
    if (
        hidden.ndim != 4
        or hidden.shape[:3] != (128, 2, 5)
        or not hidden.shape[-1]
        or hidden.dtype != np.float32
    ):
        raise ValueError("Expected FP32 markers for two displays")
    unit = _normalize(hidden.astype(float))
    position = np.argsort(order)[:, None, :, None]
    rows = np.take_along_axis(unit[:, :, :4], position, axis=2)
    left, right = np.split(rows, 2, axis=2)
    diff = (unit[:, :, 4:5] - (left + right) / 2) * (left - right)
    norm = np.linalg.norm(diff, axis=-1, keepdims=True)
    return np.divide(diff, norm, where=norm > 1e-12, out=np.zeros_like(diff))


def _solve(system, rhs):
    # The ridge penalty acts on every coordinate, including constant columns.
    system[np.diag_indices_from(system)] += 8
    cholesky = np.linalg.cholesky(system)
    return np.linalg.solve(cholesky.T, np.linalg.solve(cholesky, rhs))


def fit(panels):
    """Refit one backbone without constructing any query-dependent sign labels."""
    rows, targets = [], []
    for data, hidden in panels:
        slot, receipt = _routes(data)
        idx = np.asarray(data["index"])
        if idx.shape != (128, 3) or not np.isin(idx[:, 2], (0, 1)).all():
            raise ValueError("Incomplete training labels")
        z = _contrast(hidden, data["order"])
        rows.append(z.reshape(-1, z.shape[-1]))
        # Move the feature sign into the target in each squared residual.
        # The two display polarities cancel, while the record polarity remains.
        answer = 1 - 2 * idx[:, 2].astype(int)
        aligned = answer[:, None] * receipt[slot, :2]
        targets.append(np.repeat(aligned, 2, axis=0).ravel())
    if len(rows) != 5:
        raise ValueError("Expected five training panels")
    x, y = np.vstack(rows), np.concatenate(targets)
    if x.shape[0] < x.shape[1]:
        return x.T @ _solve(x @ x.T, y)
    return _solve(x.T @ x, x.T @ y)


def read(data, hidden, w):
    """Reconstruct 23 stages using only the routing columns and visible evidence."""
    slot, receipt = _routes(data)
    z = _contrast(hidden, data["order"])
    direction = _read({"w": w}, "w", (z.shape[-1],))
    evidence = (z @ direction).clip(-1, 1)
    d, part, case, labels = base_read(data, hidden)
    source = [0, 1, 2, 3, 4] + [5, 6, 7, 8] * 4 + [13, 14]
    d, part, case, labels = (x[source] for x in (d, part, case, labels))
    rows = np.tile(receipt, (23, 1, 1))
    rows[1:21] *= np.tile(_ORIENTATIONS, (5, 2))[:, None]
    rows[21, 4:6] *= -1
    learned = evidence * rows[:, slot, None, :2] * _DISPLAY[:, None]
    signal = d[..., None] * _DISPLAY + case * (1 - abs(d[..., None]))
    signal[0] = 0
    extra = learned.mean(-1) * (1 - abs(signal))
    mid = np.zeros_like(signal)
    mid[9:13] = extra[9:13]
    mid[13:17] = -extra[13:17]
    mid[21:] = extra[21:]
    signal[17:21] += extra[17:21]
    return {
        "drop": d,
        "labels": labels,
        "receipt": rows.reshape(23, 64),
        "part": part,
        "case": case[..., None],
        "learned": learned,
        "extra": extra[..., None],
        "mid": mid[..., None],
        "signal": signal[..., None],
    }
