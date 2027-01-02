"""R7286–87. Reconstruct both writes from neutral marker states and stored episodes."""

import numpy as np
from rtm_repair_reliant_audit import _normalize, _read, _routes, _vote
from rtm_repair_reweigh_check import _ORIENTATIONS, _coordinates, _relation


def _transport(part, slot, bank, axis):
    # A two-key softmax is a sigmoid of the logit difference. Exchange
    # the masses only, keeping each part bound to its original role.
    first = 1 / (1 + np.exp(3 * (abs(part[..., 1]) - abs(part[..., 0]))))
    first[13:17] = 1 - first[13:17]
    first[17:21] = 0.5
    mass = part * np.stack((first, 1 - first), axis=-1)
    mass[:9] = 0

    # Compute the transfer norm by contracting the role Gram matrix.
    # Each variant has two role directions, averaged without renormalizing.
    unit = _normalize(bank[:, 1] - bank[:, 2])
    roles = unit.reshape(16, 2, 2, -1).mean(1)
    gram = (roles @ roles.swapaxes(-1, -2))[slot]
    length2 = np.einsum("stbi,tij,stbj->stb", mass, gram, mass)
    projection = np.einsum("stbi,ti->stb", mass, (roles @ axis)[slot])
    return {
        "midDelta": 0.08 * np.sqrt(np.maximum(length2, 0))[..., None],
        "midDot": 0.08 * projection[..., None],
        "evidence": mass.sum(-1, keepdims=True),
    }


def read(data, hidden, bank, axis):
    """Return the expected traces for 23 conditions without using model outputs."""
    slot, base = _routes(data)
    order = np.asarray(data["order"])
    coords = _coordinates(hidden, order)
    dim = np.shape(hidden)[-1]
    values = {"bank": bank, "axis": axis}
    bank = _read(values, "bank", (64, 3, dim))
    axis = _read(values, "axis", (dim,))
    if abs(np.linalg.norm(axis) - 1) > 1e-10:
        raise ValueError("Expected a unit answer direction")

    flips = np.ones((23, 16, 2), np.int8)
    flips[1:21] = np.tile(_ORIENTATIONS, (5, 1))[:, None]
    flips[21, 4:6] = -1
    rows = base * np.tile(flips, (1, 1, 2))
    receipt = rows.reshape(23, 64)
    display = np.array([1, -1], np.int8)
    labels = receipt[:, order][:, :, None] * display[:, None]
    part = coords * rows[:, slot, None, :2] * display[:, None]
    same = abs(_vote(part).sum(-1)) == 2
    case = np.where(same, part.mean(-1), 0.0)
    case[:5] = 0
    d = _relation(data, slot, rows)
    signal = d[..., None] * display + case * (1 - abs(d[..., None]))
    signal[0] = 0
    return {
        "drop": d,
        "labels": labels,
        "receipt": receipt,
        "part": part,
        "case": case[..., None],
        "signal": signal[..., None],
        **_transport(part, slot, bank, axis),
    }
