"""Independent replay and paired-stream decision for R6072."""

import numpy as np


def _replay(groups, choice):
    """Count rejections for each branch using the two endpoint formats."""
    route = np.full(groups.shape[:-1], -1, dtype=np.int64)
    shared = np.zeros_like(route)
    separate = np.zeros_like(route)
    for state in np.moveaxis(groups, -1, 0):
        source, target = state // 2, state % 2
        # A separate check converts each source into the other format.
        separate += (1 - source) != target
        # A shared check reveals the source of the first failed round trip.
        failed = source != target
        first = failed & (route == -1)
        route[first] = source[first]
        shared += failed & (route != source)
    rejected = np.where(choice, shared, separate).sum(axis=-1)
    return (rejected + 0.65 * choice.sum(axis=-1)) / 8


def _passes(paired, minimum):
    mean = paired.mean(axis=-1)
    se = paired.std(axis=-1, ddof=1) / np.sqrt(paired.shape[-1])
    return (mean >= minimum) & (mean > 2 * se)


def verify(state, choice, cost):
    """Validate groups 17–24 and return the robust gate for each model."""
    state = np.asarray(state)
    choice = np.asarray(choice)
    cost = np.asarray(cost, dtype=np.float64)
    if state.shape != (4, 256, 24, 8) or state.dtype.kind not in "iu":
        raise ValueError("invalid state table")
    if np.any((state < 0) | (state > 3)):
        raise ValueError("endpoint states must be AA, AB, BA or BB")
    if choice.shape != (2, 9, 4, 256, 8) or choice.dtype != np.bool_:
        raise ValueError("invalid sharing decisions")
    if np.any(choice[..., 0] != choice[:, :, :1, :, 0]):
        raise ValueError("group 17 decisions differ across worlds")
    if cost.shape != (2, 9, 4, 256) or not np.isfinite(cost).all():
        raise ValueError("invalid cost table")
    replay = _replay(state[:, :, 16:], choice)
    if np.max(np.abs(cost - replay)) > 1e-12:
        raise ValueError("cost differs from endpoint replay")

    savings = replay[:, 1] - replay[:, 0]
    response = choice[:, 0, 1].mean(axis=-1) - choice[:, 0, 0].mean(axis=-1)
    return (
        _passes(savings[:, 1], 0.05)
        & (savings[:, [0, 2, 3]].mean(axis=-1) >= -0.05).all(axis=-1)
        & _passes(response, 0.20)
    )
