"""R8126 paired decisions for ordinary requests and explicit rejections."""

import numpy as np


def _validate(amount, target, keys, restored, general):
    for data, shape in (
        (amount, (2, 2, 32, 4, 2, 2, 22)),
        (target, (32, 4, 2)),
    ):
        if (
            data.shape != shape
            or data.dtype.kind not in "iu"
            or not np.isin(data, (6, 7)).all()
        ):
            raise ValueError("Expected integer quantities six or seven")
    for flag in (restored, general):
        if flag.shape != (2,) or flag.dtype.kind != "b":
            raise ValueError("Expected two Boolean preservation checks")
    if (
        keys.shape != (1536, 8)
        or keys.dtype.kind not in "biu"
        or not np.isin(keys, (0, 1)).all()
    ):
        raise ValueError("Expected binary public receipts")
    south = keys[512:].reshape(2, 32, 4, 2, 2, 8)
    if not np.array_equal(south[0], south[1]):
        raise ValueError("Expected identical receipts across wording conditions")
    old = south[0, ..., 0].astype(np.int64)
    if not (old == old[:, :1, :1, :1]).all():
        raise ValueError("Expected fixed historical approvals within each provider")
    return old


def _lead(total):
    # Single-request fit, writes disabled, strongest direct, external projection.
    controls = np.stack(
        (total[..., 1], total[..., 2], total[..., 8:].max(-1), total[..., 3]),
        axis=-1,
    )
    return total[..., :1] - controls


def _interval(wins):
    # Resample providers within each language. Use the same draw for both
    # backbones and all methods and reselect the direct winner in every draw.
    draws = np.random.default_rng(812202).integers(16, size=(4096, 2, 16))
    draws[:, 1] += 16
    freq = np.zeros((4096, 32), np.int64)
    np.add.at(freq, (np.arange(4096)[:, None], draws.reshape(4096, 32)), 1)
    sampled = freq @ wins.astype(np.int64)
    bands = np.quantile(_lead(sampled) / 32, (0.025, 0.975), axis=1)
    return bands.transpose(1, 2, 0)


def _split(correct, condition):
    masks = np.broadcast_to(condition, (32, 4, 2, 2))
    if not (masks.any() and (~masks).any()):
        raise ValueError("Expected both conditions for accuracy breakdown")
    return np.stack(
        (correct[:, :, masks].mean(2), correct[:, :, ~masks].mean(2)), axis=2
    )


def metrics(amount, target, keys, restored, general):
    """Score all 16 presentations jointly. Primary inference uses hard requests."""
    old = _validate(amount, target, keys, restored, general)
    goal = target[:, :, None, :]
    correct = amount == goal[..., None]
    wins = correct.all(axis=(3, 4, 5))
    counts = wins.sum(axis=2, dtype=np.int64)
    accuracy = correct.mean(axis=(2, 3, 4, 5))
    language = wins.reshape(2, 2, 2, 16, 22).sum(axis=3, dtype=np.int64)
    language_accuracy = correct.reshape(2, 2, 2, -1, 22).mean(3)
    # First condition means the historical approval is still correct, or
    # both requests have the same quantity. Each denominator counts rows.
    change = _split(correct, goal == 6 + old)
    equal = _split(correct, goal[..., :1] == goal[..., 1:])
    flipped = amount[..., 6] == 13 - goal

    plain_gap = counts[:, 0, 0] - counts[:, 0, 1]
    hard = counts[:, 1]
    lead = _lead(hard)
    interval = _interval(wins[:, 1])
    positive = interval[..., 0] > 0
    improved = (
        (hard[:, 0] >= 20)
        & (lead[:, :2] >= 3).all(axis=1)
        & positive[:, :2].all(axis=1)
        & (plain_gap >= -2)
        & restored
        & general
    )
    internal = (
        improved
        & (lead[:, 2:] >= 2).all(axis=1)
        & positive[:, 2:].all(axis=1)
        & (hard[:, :1] - hard[:, 4:6] >= 1).all(axis=1)
    )
    return {
        "wins": wins,
        "counts": counts,
        "accuracy": accuracy,
        "language": language,
        "languageAccuracy": language_accuracy,
        "change": change,
        "equal": equal,
        "regression": counts[:, 0] - counts[:, 1],
        "plainGap": plain_gap,
        "delta": lead / 32,
        "interval": interval,
        "improved": improved,
        "internal": internal,
        "flipCounts": flipped.all(axis=(3, 4, 5)).sum(axis=2, dtype=np.int64),
        "flipAccuracy": flipped.mean(axis=(2, 3, 4, 5)),
    }
