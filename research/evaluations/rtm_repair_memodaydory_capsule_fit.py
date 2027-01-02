"""Two fitted ridge heads and a bounded, exchange-equivariant vector message."""

import numpy as np
from rtm_repair_memodaydory_site_fit import _unit, predict
from rtm_repair_memodaydory_site_fit import fit as _fit


def fit(h, y):
    """Fit penalty-one answer and agreement heads on training scenarios only."""
    return _fit(h, y)


def propose(h, w, r):
    """Propose a signed update from current endpoints and frozen heads alone."""
    if not isinstance(h, np.ndarray) or h.ndim != 2 or h.shape[0] != 8:
        raise ValueError("Expected one batch of eight endpoints")
    # predict also checks widths, coefficient precision and finite inputs.
    with np.errstate(over="ignore", invalid="ignore"):
        levels, relations = predict(h[None], w, r)
    level, relation = levels[0], relations[0]
    if not np.isfinite(level).all() or not np.isfinite(relation).all():
        raise ValueError("Nonfinite answer or agreement score")

    states = h.astype(np.float64, copy=False)
    x = _unit(states)
    partner = np.arange(8) ^ 1
    coupling = np.tanh(relation).repeat(2)
    message = coupling * np.tanh(level[partner])
    alignment = (x * x[partner]).sum(axis=1, keepdims=True)
    perpendicular = x[partner] - alignment * x
    raw = message[:, None] * _unit(w) + coupling[:, None] * perpendicular
    direction = raw / np.maximum(1.0, np.linalg.norm(raw, axis=1, keepdims=True))

    # Scale before taking the norm to avoid squaring large endpoint values.
    scale = np.max(np.abs(states), axis=1, keepdims=True)
    scaled = states / np.where(scale > 0, scale, 1.0)
    cap = (0.05 * scale) * np.linalg.norm(scaled, axis=1, keepdims=True)
    delta = np.minimum(cap, cap[partner]) * direction
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite vector message")
    return {"level": level, "relation": relation, "message": message, "delta": delta}
