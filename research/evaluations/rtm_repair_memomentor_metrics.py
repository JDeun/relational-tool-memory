"""R8234. Action transfer after supervised rule selection."""

import numpy as np
from rtm_repair_memodispute_metrics import _lead, _validate
from rtm_repair_memosplit_metrics import interference

__all__ = ("interference", "metrics")


def _interval(wins, group, seed):
    families = wins[:, group.argsort()].reshape(2, 16, 8, 34).sum(2, dtype=np.int64)
    draw = np.random.default_rng(seed).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    weights = np.zeros((4096, 16), dtype=np.int64)
    np.add.at(weights, (np.arange(4096)[:, None], draw.reshape(4096, 16)), 1)
    # Pool paired counts within each draw before reselecting the direct reader.
    gains = _lead(weights @ families) / 128
    return np.quantile(gains, (0.025, 0.975), axis=1).transpose(1, 2, 0)


def metrics(actions, target, keep, group, restored, general, *, seed=823004):
    """Return the action criteria. The caller separately checks rule selection."""
    _validate(actions, target, keep, group, restored, general)
    hit = (actions == target[None, ..., None]) & keep[..., None]
    wins = hit.sum(axis=2) == 7
    counts = wins.sum(axis=1, dtype=np.int64)
    slot, no_check, direct = wins[..., 0], wins[..., 7], wins[..., 10]
    interval = _interval(wins, group, seed)
    # The prior reader occupies column 1 and contrast 3. Its gate is the
    # eight-sentence action improvement over the earlier fit without rule labels.
    gain = _lead(counts)
    passed = (gain >= [8, 8, 8, 8, 2, 2, 2]) & (interval[..., 0] > 0)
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
        "disagreed": ((actions[..., 0] != actions[..., 10]) & keep).sum(
            axis=(1, 2), dtype=np.int64
        ),
        "fixedDirect": (slot & ~direct).sum(axis=1, dtype=np.int64),
        "harmedDirect": (~slot & direct).sum(axis=1, dtype=np.int64),
        "delta": gain / 128,
        "interval": interval,
        "improved": improved,
        "repair": repair,
        "internal": internal,
    }
