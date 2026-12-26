"""Independent NumPy reconstruction of two-record and one-record memory reads."""

import numpy as np
from rtm_repair_orientfit_check import features
from rtm_repair_reliant_audit import _normalize, _read, _routes, _vote

_ORIENTATIONS = np.array(((1, 1), (-1, -1), (-1, 1), (1, -1)), dtype=np.int8)


def _relation(data, slot, rows):
    """Compute full positive-minus-negative spans after dropping masked supports."""
    gram = _read(data, "gram", (16, 4, 4, 4))
    cross = _read(data, "cross", (128, 4, 4))
    beta = _read(data, "beta", (20,))[:16]
    coef = 2.0 * rows / np.abs(rows).sum(-1, keepdims=True)
    products = np.einsum("kcij,skj->skci", gram, coef)
    square = np.einsum("skci,ski->skc", products, coef)
    offset = np.einsum("skci,ski->skc", products, np.abs(coef))
    top = 2 * np.einsum("tci,sti->stc", cross, coef[:, slot]) - offset[:, slot]
    denom = square[:, slot]
    x = np.divide(top, denom, out=np.zeros_like(top), where=denom > 4e-12).clip(-1, 1)

    # Each cross-record interaction flips with either input's sign. It
    # vanishes when that sign is absent. The cosine coefficients are zero.
    parity = rows[..., 0] * rows[..., 1]
    evidence = parity[..., None] * features(gram)[:, :8]
    agree, margin = np.split(evidence[:, slot], 2, axis=-1)
    design = np.concatenate((x, _vote(x), x * agree, x * margin), axis=-1)
    return np.tanh((design @ beta) / 2)


def _coordinates(hidden, order):
    """Undo the display permutation, then project onto each unsigned span."""
    hidden = np.asarray(hidden)
    if (
        hidden.ndim != 4
        or hidden.shape[:3] != (128, 2, 5)
        or not hidden.shape[-1]
        or hidden.dtype != np.float32
    ):
        raise ValueError("Expected paired FP32 marker states")
    unit = _normalize(hidden.astype(float))
    sorted_rows = np.take_along_axis(
        unit[:, :, :4], np.argsort(order)[:, None, :, None], axis=2
    )
    left, right = sorted_rows[:, :, :2], sorted_rows[:, :, 2:]
    span = left - right
    num = ((2 * unit[:, :, 4:5] - left - right) * span).sum(-1)
    den = np.square(span).sum(-1)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 4e-12).clip(-1, 1)


def read(data, hidden):
    """Return canonical relation, two marker projections, case score and visible signs."""
    slot, receipt = _routes(data)
    order = np.asarray(data["order"])
    orientation = np.ones((17, 16, 2), dtype=np.int8)
    orientation[1:9] = np.tile(_ORIENTATIONS, (2, 1))[:, None]
    orientation[10:13:2] = -1
    orientation[[13, 15], 4:6] = -1

    # Read both displayed examples first. Hiding one from the relation
    # calculation must leave its observed marker projection reconstructible.
    rows = receipt * np.tile(orientation, (1, 1, 2))
    signs = rows.reshape(17, 64)[:, order]
    signs = np.stack((signs, -signs), axis=2)
    coordinates = _coordinates(hidden, order)
    aligned = rows[:, slot, None, :2] * np.array([1, -1])[None, :, None]
    parts = coordinates * aligned
    same = np.abs(_vote(parts).sum(-1)) == 2
    case = np.where(same, parts.mean(-1), 0.0)
    case[:5] = 0
    for section, keep in ((slice(9, 11), 0), (slice(11, 13), 1), (slice(15, 17), 0)):
        case[section] = parts[section, ..., keep]
        rows[section, :, 1 - keep :: 2] = 0
    return _relation(data, slot, rows), parts, case, signs
