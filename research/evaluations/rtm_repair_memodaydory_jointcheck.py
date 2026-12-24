"""Replay the four SQL policies from pinned inputs and a frozen joint plan."""

import numpy as np
import rtm_repair_memodaycopyplan_data as policy
import rtm_repair_memodayscalelog_data as history
from rtm_repair_memodaycopyplan_measure import inputs
from rtm_repair_memodaydory_sentinelcheck import _adaptive, _equal
from rtm_repair_memodaydory_sentinelmeasure import controls


def _compile(table, histories):
    """Use a binary heap per prior. Target addresses are ranks in probe order."""
    rank = np.empty((10, 256), np.int8)
    replica = np.empty_like(rank)
    sign = np.empty((10, 256, 32), np.int8)

    def visit(h, node, groups, passed, failed):
        state = (*(groups.count(k) for k in range(1, 6)), passed, failed)
        if (h, state) not in table:
            raise ValueError("Missing reachable joint state")
        action, flips = table[h, state]
        if node >= 256:
            if action != -1 or len(flips) != 6 or any(b not in (0, 1) for b in flips):
                raise ValueError("Invalid joint terminal")
            sign[h, node - 256] = [(-1 if flips[k] else 1) for k in groups]
            return
        if action not in (0, 1, 2, 3) or len(flips):
            raise ValueError("Invalid joint decision")
        if action == 3:
            if passed + failed >= 3:
                raise ValueError("Exhausted controls")
            rank[h, node] = 32 + passed + failed
            replica[h, node] = 0
            visit(h, 2 * node, groups, passed + 1, failed)
            visit(h, 2 * node + 1, groups, passed, failed + 1)
        else:
            if action not in groups:
                raise ValueError("Infeasible second read")
            idx = groups.index(action)
            rank[h, node] = idx
            replica[h, node] = int(action != 0)
            for mismatch in (0, 1):
                updated = groups.copy()
                updated[idx] = (1 if action == 0 else 2 + action) + mismatch
                visit(h, 2 * node + mismatch, updated, passed, failed)

    for h in histories:
        visit(int(h), 1, [0] * 32, 0, 0)
    return rank, replica, sign


def _joint(tree, prior, order, old, lookup, flags):
    """Dispatch all histories together using eight observed disagreement bits."""
    rank, replica, sign = tree
    rows = np.arange(len(order))
    address = np.column_stack(
        (order, np.broadcast_to(np.arange(32, 35, dtype=np.int8), flags.shape))
    )
    reference = np.column_stack((old, np.ones_like(flags)))
    available = np.pad(lookup, ((0, 0), (0, 0), (0, 3)))
    available[:, 0, 32:] = flags
    node = np.ones(len(rows), np.int16)
    site = np.empty((len(rows), 8), np.int8)
    copy = np.empty_like(site)
    reply = np.empty_like(site)
    for step in range(8):
        s = address[rows, rank[prior, node]]
        r = replica[prior, node]
        y = available[rows, r, s]
        site[:, step], copy[:, step], reply[:, step] = s, r, y
        node = 2 * node + (y != reference[rows, s])
    pred = np.empty_like(old)
    pred[rows[:, None], order] = sign[prior, node - 256]
    return site, copy, reply, pred * old


def _paths(bank, plan, table):
    shape = bank["schedule"].shape[:-1]

    def check(arm, expected):
        for key, item in zip(("site", "copy", "reply", "pred"), expected, strict=True):
            actual = bank[key][..., arm, :]
            if arm == 0:
                # No control is available to R9668. Its entire path is link-independent.
                item = item.reshape(*shape[:-1], 1, -1)
                item = np.broadcast_to(item, actual.shape)
            _equal(f"joint arm {arm} {key}", actual, item.reshape(actual.shape))

    h, rate, twin, phase = np.indices(shape[:-1]).reshape(4, -1)
    stale = phase % 2 == 1
    order, old = bank["order"][h], bank["old"][h]
    lookup = np.where(
        stale[:, None, None], bank["cache"][h, rate, twin], bank["truth"][h, twin, None]
    )
    check(0, _adaptive(plan, order, old, lookup))

    flags = np.where(
        stale[:, None, None], bank["sentinel"][h, :, twin], np.int8(1)
    ).reshape(-1, 3)
    prior = bank["prior"][h].ravel()
    order, old, lookup = (np.repeat(a, 3, axis=0) for a in (order, old, lookup))
    sites = order[:, :5]
    replies = np.take_along_axis(lookup[:, 0], sites, axis=1)
    pred = old.copy()
    np.put_along_axis(pred, sites, replies, axis=1)
    reject = (flags < 0).any(axis=1)
    pred[reject] = old[reject]
    ids = np.broadcast_to(np.arange(32, 35, dtype=np.int8), flags.shape)
    site = np.column_stack((ids, sites))
    check(1, (site, np.zeros_like(site), np.column_stack((flags, replies)), pred))

    tree = _compile(table, np.unique(np.append(prior, 9)))
    check(2, _joint(tree, np.full_like(prior, 9), order, old, lookup, flags))
    check(3, _joint(tree, prior, order, old, lookup, flags))


def verify(bank, table):
    """Check all captured paths. Calibration and Bellman values are audited separately."""
    n = 512
    shape = (n, 3, 2, 4, 3, 4)
    prior = bank["prior"]
    if (
        prior.shape != (n, 3)
        or prior.dtype != np.int8
        or ((prior < 0) | (prior > 8)).any()
    ):
        raise ValueError("Invalid calibration counts")
    for key, width in (("site", 8), ("copy", 8), ("reply", 8), ("pred", 32)):
        x = bank[key]
        if x.shape != (*shape, width) or x.dtype != np.int8:
            raise ValueError(f"Invalid {key} capture")
        _equal(f"{key} repair and rollback", x[:, :, :, :2], x[:, :, :, 2:])
    for key, dims in (("ns", (*shape, 2)), ("pages", (2,))):
        x = bank[key]
        if x.shape != dims or x.dtype != np.int64 or (x <= 0).any():
            raise ValueError(f"Invalid SQLite {key}")
    rng = np.random.default_rng(976705)
    schedule = np.tile(np.arange(4, dtype=np.int8), (n * 72, 1))
    for row in schedule:
        rng.shuffle(row)
    _equal("schedule", bank["schedule"], schedule.reshape(shape))
    for key, value in inputs(history.read(9329)["route"], 976701).items():
        _equal(key, bank[key], value)
    _equal("sentinel", bank["sentinel"], controls(n, 976703))
    _paths(bank, policy.read(9668), table)
    return {
        "reproduced": True,
        "restored": True,
        "histories": n,
        "decisions": int(bank["schedule"].size),
        "queries": int(bank["site"].size),
        "queriesPerDecision": 8,
        "sqliteBytes": int(bank["pages"][0]) * int(bank["pages"][1]),
    }
