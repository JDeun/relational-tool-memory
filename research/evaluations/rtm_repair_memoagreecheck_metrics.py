"""R8207. Score retained decisions and preservation of correct experience."""

import numpy as np
from rtm_repair_memodispute_metrics import _lead, _validate


def _interval(wins, group):
    # Resample whole families within each language, paired across all arms.
    family = wins[:, group.argsort()].reshape(2, 16, 8, 34).sum(axis=2, dtype=np.int64)
    draws = np.random.default_rng(820304).integers(8, size=(4096, 2, 8))
    draws[:, 1] += 8
    weights = np.zeros((4096, 16), dtype=np.int64)
    np.add.at(weights, (np.arange(4096)[:, None], draws.reshape(4096, 16)), 1)
    # _lead selects the best of the 24 direct readers in each pooled draw.
    gaps = _lead(weights @ family) / 128
    return np.quantile(gaps, (0.025, 0.975), axis=1).transpose(1, 2, 0)


def metrics(actions, target, keep, group, restored, general):
    """Compare the new reader with the old nearest and matched direct readers."""
    _validate(actions, target, keep, group, restored, general)
    hit = (actions == target[None, ..., None]) & keep[..., None]
    wins = hit.sum(axis=2) == 7
    counts = wins.sum(axis=1, dtype=np.int64)
    slot, nearest, direct = wins[..., 0], wins[..., 7], wins[..., 10]
    lost = (~slot & nearest).sum(axis=1, dtype=np.int64)
    lead = _lead(counts)
    interval = _interval(wins, group)
    positive = interval[..., 0] > 0
    improved = (
        (lead[:, :2] >= 8).all(axis=1) & positive[:, :2].all(axis=1) & (lost == 0)
    )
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
        "lost": lost,
        "disagreed": (hit[..., 0] != hit[..., 10]).sum(axis=(1, 2), dtype=np.int64),
        "fixedDirect": (slot & ~direct).sum(axis=1, dtype=np.int64),
        "harmedDirect": (~slot & direct).sum(axis=1, dtype=np.int64),
        "delta": lead / 128,
        "interval": interval,
        "improved": improved,
        "repair": repair,
        "internal": internal,
    }
