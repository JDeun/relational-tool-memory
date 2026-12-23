"""R8606. Rebuild allocations by pairwise ordering under the fixed two-slot budget."""

import numpy as np
from rtm_repair_memodayselect_recount import _choose, _scores


def greatest(value):
    x = value.reshape(-1, 8)
    prior = np.arange(8)[None, :] < np.arange(8)[:, None]
    better = x[:, None, :] > x[:, :, None]
    tied = x[:, None, :] == x[:, :, None]
    return ((better | (tied & prior)).sum(axis=2) < 2).reshape(value.shape)


def _queue(first, u):
    routes = greatest(u[:, :, :, 0])
    mask = np.zeros((3, 26, 256), bool)
    for col in (0, 12, 13, 14, 20, 23):
        mask[:, col] = routes[:, 0]
    mask[:, 2] = _choose(np.random.default_rng(860003).random(256))
    mask[:, 3:5] = routes[:, 3:5]
    mask[:, 5:9] = routes[:, 7:]
    mask[:, 9] = routes[:, 6]
    mask[:, 10] = routes[:, 2]
    mask[:, 15] = _choose(first[:, 0])
    mask[:, (16, 17, 24)] = True
    mask[:, 18] = routes[:, 5]
    mask[:, 19] = routes[:, 1]
    mask[:, 21] = greatest(u[:, 0, :, 1])
    return mask


def _timed(raw, days, reread):
    order = np.random.default_rng(858404).permutation(np.arange(256) % 32)
    np.testing.assert_array_equal(raw["timedOrder"], order.reshape(32, 8), strict=True)
    pred, selected = raw["timedPred"], raw["timedMask"]
    if (
        pred.shape != (32, 4, 8)
        or pred.dtype.kind not in "iu"
        or pred.min() < 0
        or pred.max() > 7
        or selected.shape != pred.shape
        or selected.dtype != bool
    ):
        raise ValueError("Invalid measured decisions or reread masks")
    errors = np.empty((2, 4), dtype=np.int64)
    for index, arm in enumerate((0, 10, 17, 24)):
        actual = days[0, arm, np.arange(256), order]
        errors[0, index] = np.count_nonzero(actual != pred[:, index].ravel())
        errors[1, index] = np.count_nonzero(
            reread[0, arm] != selected[:, index].ravel()
        )
    return errors


def check(raw, pairs, signs, utility, direct):
    """Reconstruct first/second margins, all masks, outcomes and timed differences."""
    if (
        pairs.shape != (32, 2)
        or pairs.dtype.kind not in "iu"
        or pairs.min() < 0
        or pairs.max() > 7
        or np.any(pairs[:, 0] == pairs[:, 1])
        or signs.shape != (128,)
        or not np.isin(signs, [-1, 1]).all()
    ):
        raise ValueError("Invalid candidate days or training signs")
    if any(
        raw[k].shape != shape or not np.isfinite(raw[k]).all()
        for k, shape in (("off", (2, 256, 8)), ("values", (3, 256, 8, 8)))
    ):
        raise ValueError("Invalid disabled or written logits")

    single = _scores(raw, signs, "single")
    mask = _queue(single, utility)
    np.testing.assert_array_equal(raw["selected"], mask[:, 0], strict=True)
    dual = _scores(raw, signs, "dual")

    predicted = np.empty((3, 26, 256, 32), dtype=np.int64)
    disabled = raw["off"][0].argmax(1)[:, None]
    writes = raw["values"].argmax(-1)
    for s in range(3):
        out = predicted[s]

        def source(arm, reader, s=s):
            second = mask[s, arm]
            scores = single[s, reader].copy()
            scores[second] = dual[s, reader, second]
            return pairs.T[(scores < 0).astype(int)]

        for arm in (0, 1, 2, 15, 16, 21):
            out[arm] = writes[s, np.arange(256)[:, None], source(arm, 0)]
        out[11] = disabled
        out[14] = source(14, 0)
        used_promise = out[14] == pairs[:, 0]
        out[12] = np.where(used_promise, disabled, out[0])
        out[13] = np.where(used_promise, out[0], disabled)
        for arm, reader in enumerate((3, 4, 7, 8, 9, 10, 6, 2), start=3):
            out[arm] = source(arm, reader)
        for arm, reader in enumerate((2, 5, 1, 2), start=17):
            out[arm] = source(arm, reader)
        out[22] = pairs.T[(direct < 0).astype(int)]
        out[23] = out[22]
        out[23, mask[s, 23]] = out[17, mask[s, 23]]
        out[24] = source(24, 7)
        out[25] = source(25, 2)

    return {
        "prediction": predicted,
        "mask": mask,
        "single": single,
        "dual": dual,
        "mismatch": _timed(raw, predicted, mask),
    }
