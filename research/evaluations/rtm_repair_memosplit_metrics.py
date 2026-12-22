"""R8219. Assess use of history and a check, and measure writing interference."""

import numpy as np
from rtm_repair_memodispute_metrics import _lead, _validate


def _interval(wins, group):
    families = wins[:, group.argsort()].reshape(2, 16, 8, 34).sum(2, dtype=np.int64)
    draws = np.random.default_rng(821504).integers(8, size=(4096, 2, 8))
    draws[:, 1] += 8
    weights = np.zeros((4096, 16), np.int64)
    np.add.at(weights, (np.arange(4096)[:, None], draws.reshape(4096, 16)), 1)
    # Each draw keeps every arm paired and reselects the best direct control.
    margins = _lead(weights @ families) / 128
    return np.quantile(margins, (0.025, 0.975), axis=1).transpose(1, 2, 0)


def metrics(actions, target, keep, group, restored, general):
    """Score seven unseen states per condition. General checks here disable writes."""
    _validate(actions, target, keep, group, restored, general)
    hit = (actions == target[None, ..., None]) & keep[..., None]
    wins = hit.sum(axis=2) == 7
    counts = wins.sum(axis=1, dtype=np.int64)
    slot, no_check, direct = wins[..., 0], wins[..., 7], wins[..., 10]
    # Contrast slot with noHistory, noCheck, opposite, noHistoryFit,
    # external, off and the pooled best direct reader, respectively.
    gaps = _lead(counts)
    interval = _interval(wins, group)
    passed = (gaps >= [8, 8, 8, 2, 2, 2, 2]) & (interval[..., 0] > 0)
    improved = passed[:, :2].all(axis=1)
    repair = passed[:, 2] & restored & general
    internal = (
        improved
        & repair
        & passed[:, 3:].all(axis=1)
        & (counts[:, :1] > counts[:, 3:5]).all(axis=1)
    )
    return {
        "counts": counts,
        "rows": hit.sum(axis=(1, 2), dtype=np.int64),
        "rescued": (slot & ~no_check).sum(axis=1, dtype=np.int64),
        "lost": (~slot & no_check).sum(axis=1, dtype=np.int64),
        "disagreed": (hit[..., 0] != hit[..., 10]).sum(axis=(1, 2), dtype=np.int64),
        "fixedDirect": (slot & ~direct).sum(axis=1, dtype=np.int64),
        "harmedDirect": (~slot & direct).sum(axis=1, dtype=np.int64),
        "delta": gaps / 128,
        "interval": interval,
        "improved": improved,
        "repair": repair,
        "internal": internal,
    }


def interference(top, kl):
    """Compare first-token choices and KL from disabled to unrelated active writes."""
    top, kl = np.asarray(top), np.asarray(kl)
    if top.shape != (2, 120, 2) or top.dtype.kind not in "iu" or (top < 0).any():
        raise ValueError(
            "Expected nonnegative token IDs for 120 paired prompts per model"
        )
    if (
        kl.shape != (2, 120)
        or kl.dtype.kind != "f"
        or not np.isfinite(kl).all()
        or (kl < 0).any()
    ):
        raise ValueError("Expected finite nonnegative KL values for each prompt")
    changes = (top[..., 0] != top[..., 1]).sum(axis=1, dtype=np.int64)
    divergence = kl.mean(axis=1, dtype=np.float64)
    return {
        "generalChanges": changes,
        "generalKL": divergence,
        "preserved": (100 * (120 - changes) >= 99 * 120) & (divergence <= 0.01),
    }
