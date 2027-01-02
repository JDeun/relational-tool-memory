"""R7125. Count noisy-audit outcomes in integer units before normalization."""

import numpy as np

_WORLDS = np.array(
    [[7, 1, 1, 1], [10, 0, 0, 0], [8, 0, 1, 1], [5, 3, 1, 1], [0, 0, 5, 5]]
)
_ERROR = np.array([0, 1, 2, 3, 5])
_REPLIES = np.column_stack([10 - _ERROR, _ERROR])
_LABELS = np.array(
    [(1, 1), (-1, -1), (-1, 1), (1, -1), (0, 1), (1, 0), (0, -1), (-1, 0), (0, 0)]
)


def _mix(points):
    return np.einsum("iw,jr,...bwrpm->...ijbpm", _WORLDS, _REPLIES, points)


def _gaps(scores):
    internal = scores[..., 0]
    controls = np.stack(
        [
            internal[..., 0],
            internal[..., 1],
            internal[..., 2:6].max(-1),
            internal[..., 6],
            scores[..., 1:].max(axis=(-2, -1)),
        ],
        axis=-1,
    )
    return internal[..., 7, None] - controls


def _quality(state):
    # Count both records in each slot, including those that were withheld.
    final = _LABELS[state]
    counts = np.stack(
        [np.count_nonzero(final == sign, axis=(1, 4, 5)) for sign in (1, -1, 0)],
        axis=-1,
    )
    mixed = np.einsum("iw,jr,wrpc->ijpc", _WORLDS, _REPLIES, counts)
    return mixed / (100 * 2 * 16 * 2)


def totals(decision, state, index, passed):
    """Return conditional accuracy, mixtures, control gaps and adoption checks."""
    if (
        decision.shape != (2, 4, 2, 2, 8, 18, 128)
        or decision.dtype.kind not in "iu"
        or not np.isin(decision, (-1, 0, 1)).all()
        or state.shape != (4, 2, 2, 8, 16)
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
    if not np.array_equal(np.sort(2 * group + language), np.repeat(np.arange(16), 8)):
        raise ValueError("Each group and language must contain eight requests")

    # Correct, tied and wrong decisions contribute two, one and zero points.
    # Sum both possible variants before applying the world and noise weights.
    points = 2 + decision.sum(axis=2, dtype=np.int64) * (1 - 2 * side)
    groups = np.stack([points[..., group == g].sum(-1) for g in range(8)])
    world = groups.sum(0)
    mixed = _mix(world)
    delta = _gaps(mixed)
    leave = _gaps(mixed - _mix(groups))
    # The primary cell has 100 mixture units, two variants and two points per
    # request. Decide the 1% threshold and strict positivity before division.
    scale = 100 * 2 * 2
    accepted = (
        (100 * delta[0, 2] >= 128 * scale)
        & (leave[:, 0, 2] > 0).all(axis=0)
        & passed[:, None]
    )
    return {
        "world": world / (128 * 2 * 2),
        "mean": mixed / (128 * scale),
        "delta": delta / (128 * scale),
        "leave": leave / (112 * scale),
        "quality": _quality(state),
        "accepted": accepted,
        "both": accepted.all(0),
    }
