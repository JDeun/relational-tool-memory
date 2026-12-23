"""R8719. Sample four matched requests per notice without reading labels."""

import numpy as np
from rtm_repair_memodayprofile_data import schedule

SEED = 871901
PROBE_SEED = 871902


def design(checked, swap):
    """Select two rechecked notices per batch and one eligible account per notice.

    Only the presence of a recheck is used. The follow-up, damaged and restored
    requests all share a new status at the original account.
    """
    checked, swap = np.asarray(checked), np.asarray(swap)
    ids = np.arange(256)
    if (
        swap.shape != (256,)
        or swap.dtype != np.int64
        or ((swap < 0) | (swap >= 256) | (swap == ids)).any()
        or not np.array_equal(swap[swap], ids)
    ):
        raise ValueError("Expected 128 disjoint pairs of notices")
    if (
        checked.shape != (256, 32)
        or checked.dtype != np.int64
        or checked.min() < -1
        or checked.max() > 7
    ):
        raise ValueError("Expected int64 recheck day codes or -1")
    surveyed = checked >= 0
    if not (surveyed.reshape(256, 4, 8).sum(axis=-1) == 2).all():
        raise ValueError("Expected two rechecks per group of eight accounts")

    rng = np.random.default_rng(SEED)
    selected = np.zeros((32, 8), dtype=bool)
    for batch in selected:
        batch[rng.choice(8, size=2, replace=False)] = True
    eligible = surveyed == selected.reshape(256, 1)
    accounts = np.array(
        [rng.choice(np.flatnonzero(row)) for row in eligible], dtype=np.int64
    )
    first = rng.integers(4, size=256)
    follow = (first + rng.integers(1, 4, size=256)) % 4
    orders = 4 * accounts + np.stack((first, follow, follow, follow))
    plan = schedule(rng, 128)
    probe = 4 * np.arange(64) + np.random.default_rng(PROBE_SEED).integers(4, size=64)
    return {"orders": orders, "plan": plan, "probe": probe}
