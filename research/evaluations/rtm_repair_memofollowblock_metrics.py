"""R8186. Compare follow-up writes on the 64 single-service conditions."""

import numpy as np
from rtm_repair_memofollow_metrics import _layout


def _lead(counts):
    controls = np.stack(
        (
            counts[..., 8],
            counts[..., 9],
            counts[..., 1],
            counts[..., 3],
            counts[..., 2],
            counts[..., 11:].max(-1),
        ),
        axis=-1,
    )
    return counts[..., 0, None] - controls


def _interval(families):
    draw = np.random.default_rng(818204).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    multiplicity = np.zeros((4096, 16), np.int64)
    np.add.at(multiplicity, (np.arange(4096)[:, None], draw.reshape(4096, 16)), 1)
    # Compare on the same sampled families and pick the best direct decoder
    # after pooling all four single-service conditions within each family.
    gaps = _lead(multiplicity @ families) / 64
    return np.quantile(gaps, (0.025, 0.975), axis=1).transpose(1, 2, 0)


def metrics(actions, target, group, kind, restored, general):
    """Score all sentences strictly and test the preregistered single-service gates."""
    if actions.shape != (2, 128, 8, 23):
        raise ValueError("Expected eleven model arms and twelve direct decoders")
    order = _layout(actions, target, group, kind, restored, general)
    correct = actions == target[None, ..., None]
    wins = correct.all(axis=2)
    arranged = wins[:, order].reshape(2, 16, 8, 23)
    counts = wins.sum(axis=1, dtype=np.int64)
    families = arranged[:, :, 2:6].sum(axis=2, dtype=np.int64)
    single = families.sum(axis=1)
    gaps = _lead(single)
    interval = _interval(families)
    positive = interval[..., 0] > 0
    improved = (
        (single[:, 0] >= 32)
        & (gaps[:, 0] >= 8)
        & positive[:, 0]
        & (counts[:, 0] >= counts[:, 8])
        & restored
        & general
    )
    refit = (gaps[:, 1] >= 4) & positive[:, 1]
    internal = (
        improved
        & (gaps[:, 2:] >= 2).all(axis=1)
        & positive[:, 2:].all(axis=1)
        & (single[:, :1] > single[:, 4:6]).all(axis=1)
    )
    flip = np.isin(kind, (2, 3, 6, 7))
    changed = actions[..., 0] != actions[..., 6]
    return {
        "wins": wins,
        "counts": counts,
        "accuracy": correct.mean(axis=(1, 2)),
        "byKind": arranged.sum(axis=1, dtype=np.int64),
        "language": arranged.reshape(2, 2, 8, 8, 23).sum(axis=(2, 3), dtype=np.int64),
        "gateRates": np.column_stack(
            (changed[:, flip].mean(axis=(1, 2)), (~changed[:, ~flip]).mean(axis=(1, 2)))
        ),
        "single": single,
        "delta": gaps / 64,
        "interval": interval,
        "improved": improved,
        "refit": refit,
        "internal": internal,
    }
