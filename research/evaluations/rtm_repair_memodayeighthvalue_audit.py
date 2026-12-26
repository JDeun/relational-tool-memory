"""R9399. Verify the training rewards and replay a seven-plus-one intervention."""

import numpy as np
import rtm_repair_memodayuniquereply_audit as strict
from rtm_repair_memodaylatentgroup_audit import _array, _group, _rank
from rtm_repair_memodayprobeagain_audit import _decide, _margins

eq = np.testing.assert_array_equal


def _prefix(first, sites, old, recent, masks):
    """Index the four bits using only observed replies and hypothetical edits."""
    # Reuse the independent R9359 audit for the strict arm. The random arm is unused.
    suspect = strict._last(first, sites, 0, old, recent, masks)[..., 2]
    eligible = suspect != sites[7]
    suppressed = first.copy()
    np.put_along_axis(suppressed, suspect[..., None], 0, axis=-1)
    votes = suppressed * recent * (old != recent)
    unanimous = np.abs(votes.sum(-1)) == 6
    margins = _margins(suppressed, old, recent, masks)
    both = (np.abs(margins).sum(-1) == 6).all(-1)

    # Compare the unchanged prefix with a reversal, then both possible new replies.
    trials = np.stack((first, 2 * suppressed - first, first, first), axis=0)
    trials[2, ..., sites[7]] = -1
    trials[3, ..., sites[7]] = 1
    before, flipped, minus, plus = _decide(trials, old, recent, masks)
    changes = np.count_nonzero(before != flipped, axis=-1) >= 2
    branches = np.count_nonzero(minus != plus, axis=-1) >= 2
    bits = np.stack((unanimous, both, changes, branches), axis=-1)
    cell = np.where(eligible, bits @ [8, 4, 2, 1], -1)
    return suspect, cell


def _history(bank, i):
    old, recent, ranked = _rank(bank["totals"][i], bank["tie"][i])
    institution = np.arange(32) < 16
    group = _group(bank["episodes"][i].astype(np.int64))
    masks = np.array([[institution, ~institution], [group, ~group]])
    return np.asarray(ranked), old, recent, masks


def _train(bank, live, fit):
    strict.check(bank, live)
    count = np.zeros(16, np.int64)
    reward = np.zeros_like(count)
    hits = (live["sign"] == bank["truth"][:, :, None, None, :]).sum(-1)
    delta = hits[..., 2] - hits[..., 0]
    for i in range(128):
        suspect, cell = _prefix(live["first"][i], *_history(bank, i))
        eq(suspect, live["last"][i, ..., 2])
        eligible = cell >= 0
        np.add.at(count, cell[eligible], 1)
        np.add.at(reward, cell[eligible], delta[i][eligible])
    eq(_array(fit, "count", (16,), np.int64), count)
    eq(_array(fit, "reward", (16,), np.int64), reward)
    return reward


def check(train_bank, train_live, fit, bank, raw):
    """Rebuild each policy choice before exposing its final reply to the audit."""
    reward = _train(train_bank, train_live, fit)
    episodes = _array(bank, "episodes", (128, 32, 32), np.int8)
    _array(bank, "totals", (128, 2, 32), np.int64)
    _array(bank, "tie", (128, 32), np.int64)
    truth = _array(bank, "truth", (128, 6, 32), np.int8)
    if not np.isin(episodes, (-1, 1)).all() or not np.isin(truth, (-1, 1)).all():
        raise ValueError("Invalid incident or current direction")

    shape = (128, 6, 3, 3)
    schedule = _array(raw, "runOrder", (128, 54), np.int64)
    order = _array(raw, "order", (128, 8), np.int64)
    group = _array(raw, "group", (128, 32), np.bool_)
    damage = _array(raw, "damage", (128,), np.int64)
    first = _array(raw, "first", (128, 6, 3, 32), np.int8)
    cells = _array(raw, "cell", (128, 6, 3), np.int8)
    last = _array(raw, "last", shape, np.int64)
    probe = _array(raw, "probe", (*shape, 32), np.int8)
    sign = _array(raw, "sign", (*shape, 32), np.int8)
    for clock in ("wall", "cpu"):
        if (_array(raw, clock, shape, np.int64) <= 0).any():
            raise ValueError(f"Invalid {clock} timing")

    rng = np.random.default_rng(939701)
    eq(damage, np.random.default_rng(939702).integers(8, size=128))
    channels = np.arange(3)[None, :, None]
    for i in range(128):
        eq(schedule[i], rng.permutation(54))
        sites, old, recent, masks = _history(bank, i)
        eq(order[i], sites)
        eq(group[i], masks[1, 0])
        bad = sites[damage[i]]
        initial = np.zeros((6, 3, 32), np.int8)
        initial[..., sites[:7]] = truth[i][:, None, sites[:7]]
        initial[:, 1:, bad] *= -1
        eq(first[i], initial)
        suspect, cell = _prefix(initial, sites, old, recent, masks)
        eq(cells[i], cell)
        final = np.full((6, 3, 3), sites[7], np.int64)
        final[..., 1] = suspect
        repeat = (cell >= 0) & (reward[cell.clip(min=0)] > 0)
        final[..., 2][repeat] = suspect[repeat]
        eq(final[:, 1], final[:, 2])
        eq(last[i], final)

        answer = np.take_along_axis(truth[i, :, None, :], final, axis=-1)
        # A first visit to the eighth location can still receive a transient error.
        wrong = (final == bad) & (
            (channels == 2) | ((channels == 1) & (final == sites[7]))
        )
        answer[wrong] *= -1
        observed = np.repeat(initial[:, :, None, :], 3, axis=2)
        np.put_along_axis(observed, final[..., None], answer[..., None], axis=-1)
        eq(probe[i], observed)
        eq(sign[i], _decide(observed, old, recent, masks))
