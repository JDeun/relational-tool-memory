"""R8189. Paired comparison of state-focused and action-focused checks."""

import numpy as np

_TOTAL = 8192 * 2 * 2


def _validate(actions, truth, kind, choice):
    if actions.shape != (2, 8192, 2, 2, 2, 23) or actions.dtype.kind != "b":
        raise ValueError("Expected Boolean actions for two strategies and 23 readers")
    if truth.shape != (8192, 2, 2) or truth.dtype.kind != "b":
        raise ValueError("Expected Boolean truth for both times and quantities")
    if (
        kind.shape != (8192,)
        or kind.dtype.kind not in "iu"
        or (kind < 0).any()
        or (kind > 7).any()
    ):
        raise ValueError("Invalid condition kind")
    if (
        choice.shape != (2, 8192, 2, 23)
        or choice.dtype.kind not in "iu"
        or not np.isin(choice, (0, 1, 4, 5, 6)).all()
    ):
        raise ValueError("Invalid final check choice")


def _gaps(total):
    # Each direct reader can use either strategy. Select the best combination
    # after summing each complete draw, rather than per case or stream.
    action = total[..., 1, :]
    rivals = np.stack(
        (
            total[..., 0, 0],
            action[..., 1],
            action[..., 3],
            action[..., 2],
            total[..., 11:].max(axis=(-2, -1)),
        ),
        axis=-1,
    )
    return (action[..., :1] - rivals) / _TOTAL


def _interval(correct):
    grouped = correct.reshape(2, 32, 256, 2, 2, 2, 23).sum(
        axis=(2, 3, 4), dtype=np.int64
    )
    draw = np.random.default_rng(818804).integers(32, size=(4096, 32))
    weight = np.zeros((4096, 32), np.int64)
    np.add.at(weight, (np.arange(4096)[:, None], draw), 1)
    sampled = (weight @ grouped.reshape(2, 32, 46)).reshape(2, 4096, 2, 23)
    return np.quantile(_gaps(sampled), (0.025, 0.975), axis=1).transpose(1, 2, 0)


def metrics(actions, truth, kind, choice):
    """Evaluate query selection and internal-reader advantages independently."""
    _validate(actions, truth, kind, choice)
    correct = actions == truth[None, ..., None, None]
    times = correct.sum(axis=(1, 3), dtype=np.int64)
    counts = times.sum(axis=1)
    slot = correct[..., 0]
    baseline, adaptive = slot[..., 0], slot[..., 1]
    per_case = slot.sum(axis=(2, 3), dtype=np.int64)
    by_kind = np.stack([per_case[:, kind == i].sum(axis=1) for i in range(8)], axis=1)
    delta = _gaps(counts)
    interval = _interval(correct)
    lower = interval[..., 0]
    return {
        "counts": counts,
        "rate": counts / _TOTAL,
        "times": times,
        "kindN": np.bincount(kind.astype(np.int64), minlength=8),
        "byKind": by_kind,
        "usage": (choice[..., 0, None] == np.arange(7)).sum(axis=1, dtype=np.int64),
        "saved": (adaptive & ~baseline).sum(axis=(1, 3), dtype=np.int64),
        "lost": (~adaptive & baseline).sum(axis=(1, 3), dtype=np.int64),
        "delta": delta,
        "interval": interval,
        "improved": (delta[:, 0] >= 0.005) & (lower[:, 0] > 0),
        "internal": (delta[:, 1:] >= 0.01).all(axis=1) & (lower[:, 1:] > 0).all(axis=1),
    }
