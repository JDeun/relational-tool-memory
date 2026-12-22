"""R8147. Separate record assignment, quantity readout and corruption response."""

import numpy as np
from rtm_repair_memopairwrite_metrics import _split

_ROWS = (2, 2, 32, 4, 2, 2)
_AXES = (2, 3, 4, 5)


def _inputs(amount, target, keys, match, selected, restored, general):
    for name, x, shape, low, high in (
        ("amount", amount, (*_ROWS, 26), 6, 7),
        ("target", target, (32, 4, 2), 6, 7),
        ("keys", keys, (1536, 8), 0, 1),
        ("match", match, (1536,), 0, 1),
        ("selected", selected, (2, 1024), 0, 1),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "biu"
            or (x < low).any()
            or (x > high).any()
        ):
            raise ValueError(name)
    for check in (restored, general):
        if check.shape != (2,) or check.dtype.kind != "b":
            raise ValueError("Expected Boolean restoration and general checks")
    if not np.array_equal(keys[512:1024], keys[1024:]) or not np.array_equal(
        match[512:1024], match[1024:]
    ):
        raise ValueError("Expected identical records across wording conditions")
    x = keys[512:].astype(np.int64)
    candidates = 6 + (x[:, :1] ^ x[:, 4::2] ^ x[:, 5::2])
    labels = match[512:].astype(np.int64)
    reference = candidates[np.arange(1024), labels].reshape(_ROWS[1:])
    if not (reference == target[:, :, None, :]).all():
        raise ValueError("Target does not agree with matched records")
    index = selected.astype(np.int64)
    direct = candidates[np.arange(1024), index].reshape(_ROWS)
    if not np.array_equal(amount[..., 23], direct):
        raise ValueError("Direct U quantities disagree with selected records")
    return x[:512, 0].reshape(32, 4, 2, 2), (index == labels).reshape(_ROWS)


def _lead(counts):
    rivals = np.stack(
        (counts[..., 2], counts[..., 3], counts[..., 4], counts[..., 9:].max(-1)),
        axis=-1,
    )
    return counts[..., :1] - rivals


def _interval(hard):
    draw = np.random.default_rng(814302).integers(16, size=(4096, 2, 16))
    draw[:, 1] += 16
    freq = np.zeros((4096, 32), np.int64)
    np.add.at(freq, (np.arange(4096)[:, None], draw.reshape(4096, 32)), 1)
    gaps = _lead(freq @ hard.astype(np.int64)) / 32
    return np.quantile(gaps, (0.025, 0.975), axis=1).transpose(1, 2, 0)


def _corruption(amount, selected):
    # Only the first displayed record is changed. Compare with the writer's
    # own original answer, including rows where that answer was incorrect.
    group = selected.reshape(_ROWS)[..., None] == np.arange(2)
    flipped = amount[..., 0] != amount[..., 7]
    success = np.stack((flipped, ~flipped), axis=-1)
    n = group.sum(axis=_AXES)
    if (n == 0).any():
        raise ValueError("Expected both selections within each wording condition")
    hits = (success & group).sum(axis=_AXES)
    return hits / n, hits.sum(axis=1) / n.sum(axis=1)


def metrics(amount, target, keys, match, selected, restored, general):
    """Score frozen actions. Matched-record routing is a diagnostic only."""
    old, matched = _inputs(amount, target, keys, match, selected, restored, general)
    goal = target[:, :, None, :]
    correct = amount == goal[..., None]
    wins = correct.all(axis=(3, 4, 5))
    counts = wins.sum(axis=2, dtype=np.int64)
    slot, direct = correct[..., 0], correct[..., 23]
    teacher = np.where(matched, slot, correct[..., 1])
    teacher_wins = teacher.all(axis=(3, 4, 5))
    errors = np.stack((~slot & ~direct, ~slot & direct, slot & ~direct), axis=-1)
    corrupt, gate_rates = _corruption(amount, selected)
    plain_gap = counts[:, 0, 0] - counts[:, 0, 2]
    hard = counts[:, 1]
    lead = _lead(hard)
    interval = _interval(wins[:, 1])
    positive = interval[..., 0] > 0
    improved = (
        (hard[:, 0] >= 24)
        & (lead[:, 0] >= 4)
        & positive[:, 0]
        & (plain_gap >= -2)
        & restored
        & general
        & (gate_rates >= 0.95).all(axis=1)
    )
    internal = (
        improved
        & (lead[:, 1:] >= 2).all(axis=1)
        & positive[:, 1:].all(axis=1)
        & (hard[:, :1] - hard[:, 5:7] >= 1).all(axis=1)
    )
    return {
        "wins": wins,
        "counts": counts,
        "accuracy": correct.mean(axis=_AXES),
        "language": wins.reshape(2, 2, 2, 16, 26).sum(axis=3, dtype=np.int64),
        "languageAccuracy": correct.reshape(2, 2, 2, -1, 26).mean(axis=3),
        "change": _split(correct, goal == 6 + old),
        "equal": _split(correct, goal[..., :1] == goal[..., 1:]),
        "plainGap": plain_gap,
        "delta": lead / 32,
        "interval": interval,
        "improved": improved,
        "internal": internal,
        "teacherWins": teacher_wins,
        "teacherCounts": teacher_wins.sum(axis=2, dtype=np.int64),
        "teacherAccuracy": teacher.mean(axis=_AXES),
        "selectionCounts": matched.all(axis=(3, 4, 5)).sum(axis=2, dtype=np.int64),
        "selectionAccuracy": matched.mean(axis=_AXES),
        "agreement": (amount[..., 0] == amount[..., 23]).mean(axis=_AXES),
        "errors": errors.sum(axis=_AXES, dtype=np.int64),
        "corrupt": corrupt,
        "gateRates": gate_rates,
    }
