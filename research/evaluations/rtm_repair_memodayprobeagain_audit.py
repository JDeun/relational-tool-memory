"""R9355. Audit the eighth address, replacement reply and resulting decisions."""

import numpy as np
from rtm_repair_memodaylatentgroup_audit import _array, _group, _rank

eq = np.testing.assert_array_equal


def _margins(replies, old, recent, masks):
    # The last two axes index the partition and the two sides within it.
    votes = replies * recent * (old != recent)
    counts = votes @ masks.reshape(4, 32).T
    return counts.reshape(*replies.shape[:-1], 2, 2)


def _last(first, order, random_rank, old, recent, masks):
    """Choose using only the first seven responses, never the fault location."""
    # Try seven omissions in query order and keep the unchanged baseline last.
    trials = np.repeat(first[..., None, :], 8, axis=-2)
    trials[..., np.arange(7), order[:7]] = 0
    margins = _margins(trials, old, recent, masks)
    strength = np.abs(margins).sum(-1).max(-1)
    best = strength[..., :7].argmax(-1)
    flagged = strength[..., :7].max(-1) > strength[..., 7]
    last = np.full((*first.shape[:-1], 3), order[7], np.int64)
    last[..., 1] = np.where(flagged, order[random_rank], order[7])
    last[..., 2] = np.where(flagged, order[best], order[7])
    return last


def _decide(probe, old, recent, masks):
    margins = _margins(probe, old, recent, masks)
    evidence = np.abs(margins).sum(-1)
    # Ties retain the institution partition, and tied votes retain old.
    learned = evidence[..., 1] > evidence[..., 0]
    by_institution = margins[..., 0, :] @ masks[0]
    by_group = margins[..., 1, :] @ masks[1]
    support = np.where(learned[..., None], by_group, by_institution)
    return np.where(probe != 0, probe, np.where(support > 0, recent, old))


def check(bank, raw):
    """Recreate the seven initial observations, then overwrite one final address."""
    episodes = _array(bank, "episodes", (128, 32, 32), np.int8)
    totals = _array(bank, "totals", (128, 2, 32), np.int64)
    tie = _array(bank, "tie", (128, 32), np.int64)
    truth = _array(bank, "truth", (128, 6, 32), np.int8)
    if not np.isin(episodes, (-1, 1)).all() or not np.isin(truth, (-1, 1)).all():
        raise ValueError("Expected signed incidents and current directions")

    shape = (128, 6, 3, 3)
    order = _array(raw, "order", (128, 8), np.int64)
    group = _array(raw, "group", (128, 32), np.bool_)
    damage = _array(raw, "damage", (128,), np.int64)
    random = _array(raw, "random", (128,), np.int64)
    first = _array(raw, "first", (128, 6, 3, 32), np.int8)
    last = _array(raw, "last", shape, np.int64)
    probe = _array(raw, "probe", (*shape, 32), np.int8)
    sign = _array(raw, "sign", (*shape, 32), np.int8)
    eq(damage, np.random.default_rng(935302).integers(8, size=128))
    eq(random, np.random.default_rng(935303).integers(7, size=128))

    institution = np.arange(32) < 16
    condition = np.arange(3)[None, :, None]
    for i in range(128):
        learned = _group(episodes[i].astype(np.int64))
        eq(group[i], learned, err_msg=f"Partition mismatch in history {i}")
        masks = np.array([[institution, ~institution], [learned, ~learned]])
        old, recent, sites = _rank(totals[i], tie[i])
        sites = np.asarray(sites)
        eq(order[i], sites, err_msg=f"Rank mismatch in history {i}")
        damaged = sites[damage[i]]
        initial = np.zeros((6, 3, 32), np.int8)
        initial[:, :, sites[:7]] = truth[i][:, None, sites[:7]]
        if damage[i] < 7:
            initial[:, 1:, damaged] *= -1
        eq(first[i], initial, err_msg=f"First replies in history {i}")

        final = _last(initial, sites, random[i], old, recent, masks)
        eq(last[i], final, err_msg=f"Eighth address in history {i}")
        # A transient error affects only the first visit to a damaged address.
        # The original eighth site has never been visited, even on a clean prefix.
        reply = np.take_along_axis(truth[i, :, None, :], final, axis=-1)
        wrong = (final == damaged) & (
            (condition == 2) | ((condition == 1) & (final == sites[7]))
        )
        reply[wrong] *= -1
        observed = np.repeat(initial[:, :, None, :], 3, axis=2)
        np.put_along_axis(observed, final[..., None], reply[..., None], axis=-1)
        eq(probe[i], observed, err_msg=f"Final replies in history {i}")
        expected = _decide(observed, old, recent, masks)
        eq(sign[i], expected, err_msg=f"Final decisions in history {i}")
