"""R8620. Recount optional rereads and matched budgets using pairwise ranks."""

import numpy as np
from rtm_repair_memodayprofile_verify import _integers
from rtm_repair_memodayselect_recount import _scores

# Each control takes the internal reader's count, but ranks using its own gain.
_MATCHED = {3: 3, 4: 4, 5: 7, 6: 8, 7: 9, 8: 10, 9: 6, 10: 2, 18: 5, 19: 1}


def _rank(values):
    """Number of higher scores and earlier ties within each arrival group."""
    groups = values.reshape(*values.shape[:-1], 32, 8)
    row = groups[..., :, None]
    rival = groups[..., None, :]
    earlier = np.arange(8) < np.arange(8)[:, None]
    return np.count_nonzero((rival > row) | ((rival == row) & earlier), axis=-1)


def _queue(first, utility):
    gain = utility[..., 0]
    ranks = _rank(gain)
    eligible = (gain > 0.30).reshape(3, 11, 32, 8)
    masks = np.zeros((3, 26, 32, 8), dtype=bool)
    masks[:, 24] = ranks[:, 0] < 2
    masks[:, 0] = masks[:, 24] & eligible[:, 0]
    masks[:, 25] = (ranks[:, 2] < 2) & eligible[:, 2]
    budget = masks[:, 0].sum(-1, keepdims=True)
    for arm in (12, 13, 14, 20, 23):
        masks[:, arm] = masks[:, 0]
    for arm, reader in _MATCHED.items():
        masks[:, arm] = ranks[:, reader] < budget
    masks[:, 2] = _rank(-np.random.default_rng(861403).random(256)) < budget
    masks[:, 15] = _rank(-np.abs(first[:, 0])) < budget
    masks[:, 16:18] = True
    masks[:, 21] = _rank(utility[:, 0, :, 1]) < budget
    return masks.reshape(3, 26, 256)


def _timed(raw, prediction, mask):
    order = np.random.default_rng(858404).permutation(np.arange(256) % 32)
    np.testing.assert_array_equal(raw["timedOrder"], order.reshape(32, 8), strict=True)
    measured = _integers(raw["timedPred"], (32, 4, 8), 8)
    reread = raw["timedMask"]
    if reread.shape != measured.shape or reread.dtype != bool:
        raise ValueError("Invalid timed reread flags")
    mismatch = np.empty((2, 4), dtype=np.int64)
    for slot, arm in enumerate((0, 25, 22, 24)):
        expected = prediction[0, arm, np.arange(256), order]
        mismatch[0, slot] = np.count_nonzero(expected != measured[:, slot].ravel())
        mismatch[1, slot] = np.count_nonzero(mask[0, arm] != reread[:, slot].ravel())
    return mismatch


def check(raw, pairs, signs, utility, direct):
    """Independently reconstruct both score matrices, decisions and timed parity."""
    pairs = _integers(pairs, (32, 2), 8)
    if (
        np.any(pairs[:, 0] == pairs[:, 1])
        or signs.shape != (128,)
        or not np.isin(signs, (-1, 1)).all()
    ):
        raise ValueError("Invalid candidate days or training signs")
    for a, shape in (
        (raw["off"], (2, 256, 8)),
        (raw["values"], (3, 256, 8, 8)),
        (utility, (3, 11, 256, 2)),
        (direct, (256,)),
    ):
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError("Invalid logits, priorities or direct margins")

    single = _scores(raw, signs, "single")
    mask = _queue(single, utility)
    np.testing.assert_array_equal(raw["selected"], mask[:, 0], strict=True)
    dual = _scores(raw, signs, "dual")
    writes = raw["values"].argmax(-1)
    days = np.empty((3, 26, 256, 32), dtype=np.int64)

    def read(arm, reader):
        margin = single[:, reader].copy()
        chosen = mask[:, arm]
        margin[chosen] = dual[:, reader][chosen]
        return pairs.T[(margin < 0).astype(np.int64)]

    for arm in (0, 1, 2, 15, 16, 21, 24):
        days[:, arm] = np.take_along_axis(writes, read(arm, 0), axis=2)
    for arm, reader in _MATCHED.items():
        days[:, arm] = read(arm, reader)
    for arm in (17, 20, 25):
        days[:, arm] = read(arm, 2)
    days[:, 11] = raw["off"][0].argmax(1)[:, None]
    days[:, 14] = read(14, 0)
    personal = days[:, 14] == pairs[:, 0]
    days[:, 12] = np.where(personal, days[:, 11], days[:, 0])
    days[:, 13] = np.where(personal, days[:, 0], days[:, 11])
    days[:, 22] = pairs.T[(direct < 0).astype(np.int64)]
    days[:, 23] = np.where(mask[:, 23, :, None], days[:, 17], days[:, 22])
    return {
        "prediction": days,
        "mask": mask,
        "single": single,
        "dual": dual,
        "mismatch": _timed(raw, days, mask),
    }
