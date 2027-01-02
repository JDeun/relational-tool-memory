"""Three arrival traces over the same phased R8719 notice batches."""

import numpy as np

SEEDS = (873601, 873602, 873603)


def plan():
    """Return (trace, arrival, [phase, block]) with increasing phases per block."""
    global_rng, immediate_rng, cohort_rng = map(np.random.default_rng, SEEDS)
    phased = [(p, b) for p in range(4) for b in global_rng.permutation(32)]
    immediate = [(p, b) for b in immediate_rng.permutation(32) for p in range(4)]
    cohorts = [
        (p, b)
        for group in cohort_rng.permutation(32).reshape(4, 8)
        for p in range(4)
        for b in cohort_rng.permutation(group)
    ]
    return np.asarray((phased, immediate, cohorts), dtype=np.int64)


def canonical(arr, plan):
    """Restore the 128 batches to phase-major, then block-major order per trace."""
    x, visits = np.asarray(arr), np.asarray(plan)
    if (
        x.ndim != 3
        or x.shape[:2] != (3, 128)
        or x.shape[2] < 1
        or x.dtype.kind not in "iuf"
    ):
        raise ValueError("Expected three numeric traces of 128 nonempty batch rows")
    if (
        visits.shape != (3, 128, 2)
        or visits.dtype != np.int64
        or (visits < 0).any()
        or (visits[..., 0] >= 4).any()
        or (visits[..., 1] >= 32).any()
    ):
        raise ValueError("Expected valid int64 phase and block pairs")
    ids = visits[..., 0] * 32 + visits[..., 1]
    if not np.all(np.sort(ids, axis=1) == np.arange(128)):
        raise ValueError("Every phase and block pair must occur exactly once")
    arrivals = np.argsort(ids, axis=1)
    if (np.diff(arrivals.reshape(3, 4, 32), axis=1) <= 0).any():
        raise ValueError("Each block must visit phases in chronological order")
    return np.take_along_axis(x, arrivals[..., None], axis=-2)
