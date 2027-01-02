"""Independently enumerate the signed direction totals for one action table."""

from itertools import product

import numpy as np
from rtm_repair_memodayblindmirror_audit import _replay, _tables
from rtm_repair_memodaylatentgroup_audit import _array, _group, _rank

eq = np.testing.assert_array_equal


def _prior(old, now, sites, masks):
    # Keep coincident worlds as distinct events with their original weights.
    grouped = [
        np.where(mask == side, now, old) for mask in masks for side in (False, True)
    ]
    free = np.tile(np.where(old == now, old, 0), (256, 1))
    free[:, sites] = list(product((-1, 1), repeat=8))
    worlds = np.vstack((old, now, *grouped, free)).astype(np.int64)
    weights = np.repeat([256, 128, 2], [2, 4, 256])
    return worlds, weights


def check_plan(old, now, order, masks, total):
    """Verify every bin by forwarding 262 worlds through all 35 fault cases."""
    old, now, sites, masks = map(np.asarray, (old, now, order, masks))
    if (
        old.shape != (32,)
        or now.shape != (32,)
        or not np.isin([old, now], (-1, 1)).all()
        or masks.shape != (2, 32)
        or masks.dtype != np.bool_
        or sites.shape != (8,)
        or sites.dtype.kind not in "iu"
        or np.unique(sites).size != 8
        or (sites < 0).any()
        or (sites >= 32).any()
    ):
        raise ValueError("Invalid history or probe order")
    worlds, weights = _prior(old, now, sites, masks)
    source, rank, cause = np.indices((len(worlds), 7, 5)).reshape(3, -1)
    rows = worlds[source]
    initial = rows[:, sites[:7]]
    final = rows[:, sites]

    # A true change affects the target and both codes. A stale response
    # changes one or both observations but never the underlying target.
    changed = cause == 0
    rows[changed, sites[rank[changed]]] *= -1
    first_wrong = np.isin(cause, (0, 1, 2))
    initial[first_wrong, rank[first_wrong]] *= -1
    other_wrong = np.isin(cause, (0, 2, 3))
    final[other_wrong, rank[other_wrong]] *= -1

    # Only the prefix is relative to the old direction. The final observation
    # indexes the absolute normalized sign, including at the unvisited site.
    prefix = (initial != old[sites[:7]]) @ (1 << np.arange(7))
    signed = rows * weights[source, None]
    expected = np.zeros((128, 8, 2, 32), np.int64)
    np.add.at(
        expected,
        (prefix[:, None], np.arange(8), (final > 0).astype(int)),
        signed[:, None, :],
    )
    eq(total, expected, strict=True)


def _actions(total):
    # Marginalizing the last reply must remove all dependence on which
    # action was chosen, including for prefixes with no prior support.
    marginal = total.sum(axis=2)
    eq(marginal, np.broadcast_to(marginal[:, :1], marginal.shape))
    value = np.abs(total).sum(axis=(2, 3))
    # Start with the new address. Only strictly better actions can displace
    # it, and the lowest rank among tied repeat actions is visited first.
    winner = np.full(128, 7, dtype=np.int8)
    for j in range(7):
        winner[value[:, j] > value[np.arange(128), winner]] = j
    return winner


def _posterior(table, first, sites, old, action, total):
    """Choose a rank once, then condition on each phase's refreshed evidence."""
    changed = first[..., sites[:7]] != old[sites[:7]]
    prefix = np.packbits(changed, axis=-1, bitorder="little")[..., 0]
    fixed = np.full((6, 5, 2), 7, dtype=np.int64)
    fixed[:, :, 1] = action[prefix[:, :, 0]]
    rank = np.broadcast_to(fixed[..., None], (6, 5, 2, 3))
    site = sites[rank]
    code = (rank == 7).astype(np.int64)
    world, cause, _, phase = np.indices(rank.shape)
    bit = table[world, cause, phase, site, code]
    # The cache bit has already been physically inverted on code zero.
    positive = (bit == code).astype(np.int64)
    votes = total[prefix[:, :, None, :], rank, positive]
    sign = np.where(votes > 0, 1, np.where(votes < 0, -1, old))
    prefix_rows = np.broadcast_to(first[:, :, None], sign.shape)
    return prefix_rows, site, code, bit, sign


def check_trace(bank, plan, raw):
    """Audit all actions and observations and four exhaustive prior expansions."""
    episodes = _array(bank, "episodes", (128, 32, 32), np.int8)
    totals = _array(bank, "totals", (128, 2, 32), np.int64)
    tie = _array(bank, "tie", (128, 32), np.int64)
    truth = _array(bank, "truth", (128, 6, 32), np.int8)
    damage = _array(bank, "damage", (128,), np.int64)
    if not np.isin(episodes, (-1, 1)).all() or not np.isin(truth, (-1, 1)).all():
        raise ValueError("Invalid incidents or baseline directions")
    eq(damage, np.random.default_rng(941101).integers(7, size=128))
    group = _array(plan, "group", (128, 32), np.bool_)
    order = plan["order"]
    if order.dtype.kind not in "iu" or order.shape != (128, 8):
        raise ValueError("Invalid probe order")
    eq(_array(raw, "group", group.shape, group.dtype), group)
    eq(_array(raw, "order", order.shape, order.dtype), order)
    total = _array(plan, "total", (128, 128, 8, 2, 32), np.int64)
    action = _array(plan, "action", (128, 128), np.int8)
    schedule = _array(raw, "runOrder", (128, 120), np.int64)
    rng = np.random.default_rng(941301)
    shape = (128, 6, 5, 4, 3)
    fields = {
        "first": _array(raw, "first", (*shape, 32), np.int8),
        "last": _array(raw, "last", shape, np.int64),
        "code": _array(raw, "code", shape, np.int64),
        "bit": _array(raw, "bit", shape, np.int64),
        "sign": _array(raw, "sign", (*shape, 32), np.int8),
    }
    for clock in ("wall", "cpu"):
        if (_array(raw, clock, shape[:-1], np.int64) <= 0).any():
            raise ValueError(f"Invalid {clock} timing")
    institution = np.arange(32) < 16
    for i in range(128):
        eq(schedule[i], rng.permutation(120))
        learned = _group(episodes[i].astype(np.int64))
        eq(group[i], learned)
        old, now, ranked = _rank(totals[i], tie[i])
        sites = np.asarray(ranked)
        eq(order[i], sites)
        masks = np.stack((institution, learned))
        if i in (0, 31, 73, 127):
            check_plan(old, now, sites, masks, total[i])
        best = _actions(total[i])
        eq(action[i], best)
        cache = _tables(truth[i], sites[damage[i]])
        partitions = np.stack((masks, ~masks), axis=1)
        previous = _replay(cache, 1, sites, 0, old, now, partitions)
        initial = previous[0][:, :, 0]
        updated = _posterior(cache, initial, sites, old, best, total[i])
        for (key, rows), original, posterior in zip(
            fields.items(), previous, updated, strict=True
        ):
            # Original arms 0 and 2 are new-site and strict alternate-code.
            eq(rows[i, :, :, :2], original[:, :, [0, 2]], err_msg=f"{key}, stream {i}")
            eq(rows[i, :, :, 2:], posterior, err_msg=f"{key}, stream {i}")
    for rows in fields.values():
        eq(rows[:, :, 0, :, 0], rows[:, :, 2, :, 0])
        eq(rows[:, :, :, :, 0], rows[:, :, :, :, 2])
