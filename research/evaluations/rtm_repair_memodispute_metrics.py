"""R8195. Evaluate the seven situations not used for clarification."""

import numpy as np


def _validate(actions, target, keep, group, restored, general):
    for name, x, shape in (
        ("actions", actions, (2, 128, 8, 34)),
        ("target", target, (128, 8)),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "biu"
            or not np.isin(x, (0, 1)).all()
        ):
            raise ValueError(f"Expected binary {name} of shape {shape}")
    if (
        keep.shape != (2, 128, 8)
        or keep.dtype.kind != "b"
        or not (keep.sum(axis=2) == 7).all()
    ):
        raise ValueError("Keep exactly seven situations per model and sentence")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected 16 groups with eight sentences each")
    if any(x.shape != (2,) or x.dtype.kind != "b" for x in (restored, general)):
        raise ValueError("Expected two Boolean checks per preservation measure")


def _lead(total):
    # Column 33 is the opposite-answer control, outside the 24 direct readers.
    direct = total[..., 9:33].max(axis=-1, keepdims=True)
    controls = np.concatenate((total[..., [6, 7, 33, 1, 2, 8]], direct), axis=-1)
    return total[..., :1] - controls


def _interval(wins, group):
    # Every draw keeps all eight sentences in a family together. Select the
    # strongest direct control only after pooling both languages in a draw.
    family = wins[:, group.argsort()].reshape(2, 16, 8, 34).sum(axis=2, dtype=np.int64)
    rows = np.random.default_rng(819104).integers(8, size=(4096, 2, 8))
    rows[:, 1] += 8
    weights = np.zeros((4096, 16), np.int64)
    np.add.at(weights, (np.arange(4096)[:, None], rows.reshape(4096, 16)), 1)
    gains = _lead(weights @ family) / 128
    return np.quantile(gains, (0.025, 0.975), axis=1).transpose(1, 2, 0)


def metrics(actions, target, keep, group, restored, general):
    """Score full profiles, paired replacements and three preregistered gates."""
    _validate(actions, target, keep, group, restored, general)
    hit = (actions == target[None, ..., None]) & keep[..., None]
    wins = hit.sum(axis=2) == 7
    counts = wins.sum(axis=1, dtype=np.int64)
    slot, nearest = wins[..., 0], wins[..., 7]
    lead = _lead(counts)
    interval = _interval(wins, group)
    positive = interval[..., 0] > 0
    improved = (lead[:, :2] >= 8).all(axis=1) & positive[:, :2].all(axis=1)
    repair = (lead[:, 2] >= 8) & positive[:, 2] & restored & general
    internal = (
        improved
        & repair
        & (lead[:, 3:] >= 2).all(axis=1)
        & positive[:, 3:].all(axis=1)
        & (counts[:, :1] > counts[:, 3:5]).all(axis=1)
    )
    return {
        "counts": counts,
        "rows": hit.sum(axis=(1, 2), dtype=np.int64),
        "rescued": (slot & ~nearest).sum(axis=1, dtype=np.int64),
        "lost": (~slot & nearest).sum(axis=1, dtype=np.int64),
        "delta": lead / 128,
        "interval": interval,
        "improved": improved,
        "repair": repair,
        "internal": internal,
    }
