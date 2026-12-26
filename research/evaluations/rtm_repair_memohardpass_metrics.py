"""R8264. Test forced selection, transfer fidelity and internal advantage."""

import numpy as np


def _validate(actions, target, keep, group):
    if actions.shape != (2, 2, 128, 8, 28) or actions.dtype.kind != "b":
        raise ValueError("Expected binary decisions for two histories and two models")
    if (
        target.shape != (128, 8)
        or target.dtype.kind not in "iu"
        or not np.isin(target, (0, 1)).all()
    ):
        raise ValueError("Expected binary integer targets")
    if (
        keep.shape != (2, 128, 8)
        or keep.dtype.kind != "b"
        or not (keep.sum(axis=2) == 7).all()
    ):
        raise ValueError("Exactly seven states must remain per model and wording")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected sixteen language-specific families of eight")


def _gaps(totals):
    strongest = totals[..., 4:].max(axis=-1, keepdims=True)
    return totals[..., :1] - np.concatenate((totals[..., 1:4], strongest), axis=-1)


def _interval(wins, group):
    draws = np.random.default_rng(826304).integers(8, size=(4096, 2, 8))
    draws[:, 1] += 8
    frequencies = np.zeros((4096, 16), dtype=np.int64)
    np.add.at(frequencies, (np.arange(4096)[:, None], draws.reshape(4096, 16)), 1)
    ordered = wins[:, :, np.argsort(group)]
    families = ordered.reshape(2, 2, 16, 8, 28).sum(axis=3, dtype=np.int64)
    sampled = frequencies @ families
    # Reselect the strongest direct control for each draw and model.
    changes = _gaps(sampled) / 128
    return np.quantile(changes, (0.025, 0.975), axis=2).transpose(1, 2, 3, 0)


def metrics(actions, target, keep, group):
    """Return paired diagnostics and three independently evaluated criteria."""
    _validate(actions, target, keep, group)
    correct = (actions == target[None, None, :, :, None]) & keep[None, ..., None]
    wins = correct.sum(axis=3) == 7
    counts = wins.sum(axis=2, dtype=np.int64)
    rows = correct.sum(axis=(2, 3), dtype=np.int64)
    differed = (actions[..., 0] != actions[..., 3]) & keep[None]
    disagreed = differed.sum(axis=(2, 3), dtype=np.int64)
    gaps = _gaps(counts)
    interval = _interval(wins, group)
    passes = (gaps >= 2) & (interval[..., 0] > 0)
    return {
        "counts": counts,
        "rows": rows,
        "disagreed": disagreed,
        "delta": gaps / 128,
        "interval": interval,
        "improved": passes[..., :2].all(axis=-1),
        "faithful": (disagreed <= 8) & (gaps[..., 2] >= -1),
        "internal": passes[..., 2:].all(axis=-1),
    }
