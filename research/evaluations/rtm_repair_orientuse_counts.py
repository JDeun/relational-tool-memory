"""R7131/R7140. Exact counts for the learned replay policy and its controls."""

import numpy as np
from rtm_repair_noisyaudit_counts import _mix, _quality


def _gaps(counts):
    """Reselect both controls within each mixture, model and retained subset."""
    prior = counts[..., :8, 0].max(-1)
    external = counts[..., 1:].max((-2, -1))
    return counts[..., 10, 0, None] - np.stack([prior, external], axis=-1)


def totals(decision, state, index, passed):
    """Return R7125 frequencies for eleven policies with 18 or 23 readers."""
    if (
        decision.shape not in ((2, 4, 2, 2, 11, 18, 128), (2, 4, 2, 2, 11, 23, 128))
        or decision.dtype.kind not in "iu"
        or not np.isin(decision, (-1, 0, 1)).all()
        or state.shape != (4, 2, 2, 11, 16)
        or state.dtype.kind not in "iu"
        or not np.isin(state, np.arange(9)).all()
    ):
        raise ValueError("Invalid votes or final record states")
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], np.arange(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Invalid request assignments or restoration flags")
    group, language, side = index.astype(int).T
    if not (np.bincount(2 * group + language, minlength=16) == 8).all():
        raise ValueError("Each group and language must contain eight requests")

    # One point for a tie and two for a hit, summed over both checked variants.
    points = 2 + decision.sum(axis=2, dtype=np.int64) * (1 - 2 * side)
    by_group = np.stack([points[..., group == g].sum(-1) for g in range(8)])
    world = by_group.sum(0)
    mixed = _mix(world)
    delta = _gaps(mixed)
    leave = _gaps(mixed - _mix(by_group))
    # R7125 mixes in hundredths. Apply the inclusive 1 pp threshold and
    # strict omission checks before the first division.
    unit = 2 * 2 * 100
    accepted = (
        (100 * delta[0, 2] >= 128 * unit)
        & (leave[:, 0, 2] > 0).all(axis=0)
        & passed[:, None]
    )
    return {
        "world": world / (128 * 4),
        "mean": mixed / (128 * unit),
        "quality": _quality(state),
        "delta": delta / (128 * unit),
        "leave": leave / (112 * unit),
        "accepted": accepted,
        "both": accepted.all(0),
    }
