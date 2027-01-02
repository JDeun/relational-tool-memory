"""R7137. Independent half-point counts and leave-one-pair-out decisions."""

import numpy as np

_MINIMUM_PP = np.array([1, 3, 1, 1, 1, 1, 1, 1, 1])


def _gaps(points):
    """Recompute each strongest control after pooling only retained groups."""
    text = points[..., 6:18].max(-1)
    direct = points[..., np.r_[0:2, 6:28, 32, 35:43]].max(-1)
    after = points[..., np.r_[28:32, 43:47]].max(-1)
    against = np.concatenate(
        (points[..., [0, 2, 3, 4, 33, 34]], direct[..., None], after[..., None]),
        axis=-1,
    )
    return np.concatenate(
        ((points[..., 32] - text)[..., None], points[..., 5, None] - against), axis=-1
    )


def totals(choice, index, passed):
    """Return per-language and per-group scores and nine preregistered contrasts."""
    if (
        choice.shape != (2, 47, 128)
        or choice.dtype.kind not in "iu"
        or not np.isin(choice, (-1, 0, 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Invalid decisions or restoration flags")
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], np.arange(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid request assignments")
    group, lang, side = index.astype(int).T
    if not (np.bincount(2 * group + lang, minlength=16) == 8).all():
        raise ValueError("Expected eight requests per language in each pair")

    # A hit is worth two points, a tie one and a miss zero.
    points = 1 + choice * (1 - 2 * side)
    by_group = np.stack([points[..., group == i].sum(-1) for i in range(8)])
    by_language = np.stack([points[..., lang == i].sum(-1) for i in range(2)])
    total = by_group.sum(0)
    delta = _gaps(total)
    leave = _gaps(total - by_group)
    accepted = (
        (100 * delta >= 2 * 128 * _MINIMUM_PP) & (leave > 0).all(0) & passed[:, None]
    )
    both = accepted.all(0)
    return {
        "mean": total / (2 * 128),
        "group": by_group / (2 * 16),
        "language": by_language / (2 * 64),
        "delta": delta / (2 * 128),
        "leave": leave / (2 * 112),
        "accepted": accepted,
        "both": both,
        "adopt": np.asarray(both[1:].all()),
    }
