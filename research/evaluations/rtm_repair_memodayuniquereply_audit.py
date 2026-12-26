"""R9359. Independently replay all four choices of the eighth observation."""

import numpy as np
from rtm_repair_memodaylatentgroup_audit import _array, _group, _rank
from rtm_repair_memodayprobeagain_audit import _decide, _margins

eq = np.testing.assert_array_equal


def _last(first, sites, random_rank, old, recent, masks):
    """Choose from the first seven replies without seeing the damaged rank."""
    # Keep the full set first, then suppress one response at a time in rank order.
    trials = np.repeat(first[..., None, :], 8, axis=-2)
    trials[..., np.arange(1, 8), sites[:7]] = 0
    strength = np.abs(_margins(trials, old, recent, masks)).sum(-1).max(-1)
    full, omitted = strength[..., 0], strength[..., 1:]
    votes = np.count_nonzero(first * (old != recent), axis=-1)
    strict = (full < 6) & (votes == 7) & (np.count_nonzero(omitted == 6, axis=-1) == 1)
    loose = omitted.max(-1) > full
    # argmax returns the earliest rank on a tie under the original rule.
    suspect = sites[omitted.argmax(-1)]
    last = np.full((*first.shape[:-1], 4), sites[7], np.int64)
    last[..., 1] = np.where(strict, sites[random_rank], sites[7])
    last[..., 2] = np.where(strict, suspect, sites[7])
    last[..., 3] = np.where(loose, suspect, sites[7])
    return last


def check(bank, raw, seed=935701):
    """Verify the schedule, observation budget, replacements and final routing."""
    episodes = _array(bank, "episodes", (128, 32, 32), np.int8)
    totals = _array(bank, "totals", (128, 2, 32), np.int64)
    tie = _array(bank, "tie", (128, 32), np.int64)
    truth = _array(bank, "truth", (128, 6, 32), np.int8)
    if not np.isin(episodes, (-1, 1)).all() or not np.isin(truth, (-1, 1)).all():
        raise ValueError("Expected signed incidents and current directions")

    shape = (128, 6, 3, 4)
    schedule = _array(raw, "runOrder", (128, 72), np.int64)
    order = _array(raw, "order", (128, 8), np.int64)
    group = _array(raw, "group", (128, 32), np.bool_)
    damage = _array(raw, "damage", (128,), np.int64)
    random = _array(raw, "random", (128,), np.int64)
    first = _array(raw, "first", (128, 6, 3, 32), np.int8)
    last = _array(raw, "last", shape, np.int64)
    probe = _array(raw, "probe", (*shape, 32), np.int8)
    sign = _array(raw, "sign", (*shape, 32), np.int8)
    for clock in ("wall", "cpu"):
        if (_array(raw, clock, shape, np.int64) <= 0).any():
            raise ValueError(f"Invalid {clock} timing")
    rng = np.random.default_rng(seed)
    eq(damage, np.random.default_rng(seed + 1).integers(8, size=128))
    eq(random, np.random.default_rng(seed + 2).integers(7, size=128))

    institution = np.arange(32) < 16
    condition = np.arange(3)[None, :, None]
    for i in range(128):
        eq(schedule[i], rng.permutation(72), err_msg=f"Run order in history {i}")
        learned = _group(episodes[i].astype(np.int64))
        eq(group[i], learned, err_msg=f"Partition in history {i}")
        masks = np.array([[institution, ~institution], [learned, ~learned]])
        old, recent, ranked = _rank(totals[i], tie[i])
        sites = np.asarray(ranked)
        eq(order[i], sites, err_msg=f"Site order in history {i}")
        damaged = sites[damage[i]]
        initial = np.zeros((6, 3, 32), np.int8)
        initial[:, :, sites[:7]] = truth[i][:, None, sites[:7]]
        if damage[i] < 7:
            initial[:, 1:, damaged] *= -1
        eq(first[i], initial, err_msg=f"First replies in history {i}")

        final = _last(initial, sites, random[i], old, recent, masks)
        eq(last[i], final, err_msg=f"Eighth address in history {i}")
        # Rechecking an earlier address corrects only transient errors.
        reply = np.take_along_axis(truth[i, :, None, :], final, axis=-1)
        wrong = (final == damaged) & (
            (condition == 2) | ((condition == 1) & (final == sites[7]))
        )
        reply[wrong] *= -1
        observed = np.repeat(initial[:, :, None, :], 4, axis=2)
        np.put_along_axis(observed, final[..., None], reply[..., None], axis=-1)
        eq(probe[i], observed, err_msg=f"Final replies in history {i}")
        expected = _decide(observed, old, recent, masks)
        eq(sign[i], expected, err_msg=f"Final decisions in history {i}")
