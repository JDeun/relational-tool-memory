"""R8267. Compare one historical audit with one current diagnostic."""

import numpy as np


def _lead(count):
    direct = count[..., 2:].max(axis=(-1, -2))
    reference = np.stack((count[..., 1, 0], count[..., 2, 0], direct), axis=-1)
    return count[..., 0, 0, None] - reference


def metrics(actions, target, keep, group):
    """Mix clean and stale outcomes before choosing the strongest direct control."""
    actions, target, keep, group = map(np.asarray, (actions, target, keep, group))
    if actions.shape != (2, 2, 128, 8, 3, 26) or actions.dtype.kind != "b":
        raise ValueError("Expected boolean decisions for both memories and backbones")
    if (
        target.shape != (128, 8)
        or target.dtype.kind not in "iu"
        or not ((target == 0) | (target == 1)).all()
    ):
        raise ValueError("Expected binary target integers")
    if (
        keep.shape != (2, 128, 8)
        or keep.dtype.kind != "b"
        or not (keep.sum(-1) == 7).all()
    ):
        raise ValueError("Expected seven scored rows per model and wording")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected eight wordings in each of 16 families")

    correct = actions == target[None, None, :, :, None, None]
    wins = (correct | ~keep[None, :, :, :, None, None]).all(axis=3)
    counts = wins.sum(axis=2, dtype=np.int64)
    grouped = wins[:, :, group.argsort()].reshape(2, 2, 16, 8, 3, 26)
    clean, stale = grouped.sum(axis=3, dtype=np.int64)
    draw = np.random.default_rng(826604).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    weights = np.zeros((4096, 16), np.int64)
    np.add.at(weights, (np.arange(4096)[:, None], draw.reshape(4096, 16)), 1)

    rates, deltas, intervals = [], [], []
    for error in (1, 5, 9):
        # Work in integer tenths through subtraction so exact ties stay zero.
        families = (10 - error) * clean + error * stale
        total = families.sum(axis=1)
        rates.append(total / 1280)
        deltas.append(_lead(total) / 1280)
        sampled = weights @ families.reshape(2, 16, -1)
        gains = _lead(sampled.reshape(2, 4096, 3, 26)) / 1280
        bounds = np.quantile(gains, (0.025, 0.975), axis=1)
        intervals.append(bounds.transpose(1, 2, 0))
    delta = np.stack(deltas)
    interval = np.stack(intervals)
    passes = (delta >= [0.01, 0.01, 0.02]) & (interval[..., 0] > 0)
    useful = passes[..., :2].all(axis=-1)
    return {
        "counts": counts,
        "rate": np.stack(rates),
        "delta": delta,
        "interval": interval,
        "useful": useful,
        "internal": useful & passes[..., 2],
    }
