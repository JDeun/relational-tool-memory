"""R8108. Score both queries across all four independent service changes."""

import numpy as np


def _gaps(counts):
    """Select the strongest variant in each comparison family within a sample."""
    rivals = np.stack(
        (
            np.maximum(counts[..., 1], counts[..., 5]),
            np.maximum(counts[..., 2], counts[..., 6]),
            counts[..., 9:].max(axis=-1),
        ),
        axis=-1,
    )
    return counts[..., :1] - rivals


def evaluate(target, amount, restored):
    """Keep all eight answers from a service pair together in each resample."""
    for array, shape in ((target, (32, 4, 2)), (amount, (2, 32, 4, 2, 19))):
        if (
            array.shape != shape
            or array.dtype.kind not in "iu"
            or not np.isin(array, (6, 7)).all()
        ):
            raise ValueError("Expected integer quantities six and seven")
    same = target[..., 0] == target[..., 1]
    if not (same == [True, False, False, True]).all():
        raise ValueError("Expected equal targets for states zero and three only")
    if restored.shape != (2,) or restored.dtype.kind != "b":
        raise ValueError("Expected one Boolean restoration result per model")

    correct = amount == target[None, ..., None]
    wins = correct.all(axis=(2, 3))
    counts = wins.sum(axis=1, dtype=np.int64)
    accuracy = np.stack(
        [
            np.take(correct, states, axis=2).mean(axis=(1, 2, 3))
            for states in ((0, 3), (1, 2))
        ],
        axis=1,
    )
    gaps = _gaps(counts)
    draw = np.random.default_rng(810402).integers(32, size=(4096, 32))
    samples = wins[:, draw].sum(axis=2, dtype=np.int64)
    interval = np.quantile(_gaps(samples) / 32, [0.025, 0.975], axis=1).transpose(
        1, 2, 0
    )

    slot = counts[:, 0]
    improved = (
        (slot >= 24)
        & (slot - counts[:, 4] >= 4)
        & (accuracy[:, :, 0] >= 0.85).all(axis=1)
        & restored
    )
    # Removing the joint slot uses raw scores. Removing individual slots
    # retains the difference between the original and flipped evidence.
    internal = (
        improved
        & (gaps >= 2).all(axis=1)
        & (interval[..., 0] > 0).all(axis=1)
        & (slot[:, None] - counts[:, [7, 3]] >= 1).all(axis=1)
    )
    return {
        "wins": wins,
        "counts": counts,
        "accuracy": accuracy,
        "delta": gaps / 32,
        "interval": interval,
        "improved": improved,
        "internal": internal,
    }
