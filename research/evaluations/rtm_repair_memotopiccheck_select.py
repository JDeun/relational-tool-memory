"""R8095. Choose eight service pairs per signal from frozen pre-audit predictions."""

import numpy as np


def _array(value, shape, kinds):
    if (
        value.shape != shape
        or value.dtype.kind not in kinds
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"Expected finite {kinds} array of shape {shape}")
    return value


def _actions(value, count):
    actions = _array(value, (2, 256, count, 2), "iu")
    if (
        not np.isin(actions[..., 0], (0, 1)).all()
        or not np.isin(actions[..., 1], np.arange(1, 9)).all()
    ):
        raise ValueError("Invalid lane or quantity")
    return actions.astype(np.int64, copy=False)


def _probability(logits, chosen):
    # Subtract the maximum per field before exponentiation. Quantity logits
    # already condition on the lane selected in this same row.
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    selected = np.take_along_axis(weights, chosen[..., None], axis=-1)[..., 0]
    return selected / weights.sum(axis=-1)


def select(y, h):
    """Use both service orders and queries. No target or approval is required."""
    # In each group the four ambiguous rows follow the four clear rows.
    rows = np.arange(256).reshape(32, 8)[:, 4:]
    pred = _actions(y["pred"], 8)[:, rows]
    actions = np.concatenate(
        (
            pred[..., [0, 2, 1], :],
            _actions(y["direct"], 9)[:, rows],
            _actions(h["action"], 3)[:, rows],
        ),
        axis=3,
    )
    joint = np.ones((2, 32, 4, 2), dtype=np.float64)
    for field, (name, size) in enumerate((("laneLogits", 2), ("amountLogits", 8))):
        raw = _array(y[name], (2, 256, 8, size), "f")
        values = raw[:, rows][..., [0, 2], :].astype(np.float64)
        joint *= _probability(values, actions[..., :2, field] - field)

    # Router archive order is initial, slot, external. The selector order is
    # slot, external, initial. A tied similarity contributes a zero sign.
    margin = _array(h["margin"], (2, 256, 3), "f")[:, rows].astype(np.float64)
    strength = np.abs(margin[..., [1, 2, 0]])
    sim = _array(y["sim"], (2, 512, 2, 6), "f")[:, 256 + rows].astype(np.float64)
    vote = np.abs(np.sign(sim[..., 0, :] - sim[..., 1, :]).mean(axis=-1, keepdims=True))
    confidence = np.concatenate((joint, strength, vote), axis=-1).min(axis=2)

    priority = np.random.default_rng(809501).permutation(32)
    # Sort in the common priority order so equal signal values use the
    # earliest elements of the permutation, not the smallest permuted values.
    indices = np.argsort(confidence[:, priority, :], axis=1, kind="stable")
    selected = np.zeros((2, 32, 7), dtype=bool)
    np.put_along_axis(selected[..., :6], priority[indices[:, :8]], True, axis=1)
    selected[:, priority[:8], 6] = True
    return {"action": actions, "confidence": confidence, "selected": selected}
