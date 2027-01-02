"""R8171. Strict follow-up decisions across all eight service situations."""

import numpy as np


def _layout(actions, target, group, kind, restored, general):
    if actions.ndim != 4 or actions.shape[:3] != (2, 128, 8) or actions.shape[-1] < 10:
        raise ValueError("Expected eight model arms and at least two direct methods")
    if target.shape != (128, 8) or any(
        x.dtype.kind not in "iu" or not np.isin(x, (0, 1)).all()
        for x in (actions, target)
    ):
        raise ValueError("Expected binary integer actions and targets")
    for name, x, limit in (("group", group, 16), ("kind", kind, 8)):
        if (
            x.shape != (128,)
            or x.dtype.kind not in "iu"
            or (x < 0).any()
            or (x >= limit).any()
        ):
            raise ValueError(name)
    if any(x.shape != (2,) or x.dtype.kind != "b" for x in (restored, general)):
        raise ValueError("Expected two Boolean checks per preservation measure")
    index = 8 * group.astype(np.int64) + kind.astype(np.int64)
    order = index.argsort()
    if not np.array_equal(index[order], np.arange(128)):
        raise ValueError(
            "Each wording family must contain every condition exactly once"
        )
    return order


def _lead(counts):
    rivals = np.stack(
        (counts[..., 1], counts[..., 3], counts[..., 2], counts[..., 8:].max(-1)),
        axis=-1,
    )
    return counts[..., 0, None] - rivals


def _interval(families):
    draw = np.random.default_rng(816704).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    # Keep each family intact across backbones and methods. Reselect the
    # highest-scoring direct method only after aggregating each paired draw.
    multiplicity = np.zeros((4096, 16), np.int64)
    np.add.at(multiplicity, (np.arange(4096)[:, None], draw.reshape(4096, 16)), 1)
    gaps = _lead(multiplicity @ families) / 128
    return np.quantile(gaps, (0.025, 0.975), axis=1).transpose(1, 2, 0)


def metrics(actions, target, group, kind, restored, general):
    """Grade strict sentence success in input order and resample by language."""
    order = _layout(actions, target, group, kind, restored, general)
    correct = actions == target[None, ..., None]
    wins = correct.all(axis=2)
    arranged = wins[:, order].reshape(2, 16, 8, -1)
    families = arranged.sum(axis=2, dtype=np.int64)
    counts = families.sum(axis=1)
    gaps = _lead(counts)
    interval = _interval(families)
    positive = interval[..., 0] > 0
    improved = (
        (counts[:, 0] >= 64)
        & (gaps[:, :2] >= 8).all(axis=1)
        & positive[:, :2].all(axis=1)
        & restored
        & general
    )
    internal = (
        improved
        & (gaps[:, 2:] >= 4).all(axis=1)
        & positive[:, 2:].all(axis=1)
        & (counts[:, :1] > counts[:, 4:6]).all(axis=1)
    )
    # Compare the original and intervened answers, even on original errors.
    should_switch = np.isin(kind, (2, 3, 6, 7))
    changed = actions[..., 0] != actions[..., 6]
    rates = np.column_stack(
        (
            changed[:, should_switch].mean(axis=(1, 2)),
            (~changed[:, ~should_switch]).mean(axis=(1, 2)),
        )
    )
    return {
        "wins": wins,
        "counts": counts,
        "accuracy": correct.mean(axis=(1, 2)),
        "language": families.reshape(2, 2, 8, -1).sum(axis=2),
        "byKind": arranged.sum(axis=1, dtype=np.int64),
        "delta": gaps / 128,
        "interval": interval,
        "improved": improved,
        "internal": internal,
        "gateRates": rates,
    }
