"""Post-seal replay of the paired sentinel study, independent of the SQL runner."""

import numpy as np
import rtm_repair_memodaycopyplan_data as policy
import rtm_repair_memodayscalelog_data as history
from rtm_repair_memodaycopyplan_replay import _table
from rtm_repair_memodaypartial_exact import replay as posterior


def _equal(name, actual, expected):
    if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
        raise ValueError(f"Failed sentinel replay for {name}")


def _worlds(bank, route, n):
    """Redraw histories and cache errors without the measurement generator."""
    _equal("route", bank["route"], route)
    rng = np.random.default_rng(976501)
    initial = rng.choice(np.array([-1, 1], np.int8), size=(n, 32))
    keys = np.empty((n, 32, 32, 2), route.dtype)
    actions = np.empty(keys.shape, np.int8)
    for i, signs in enumerate(initial):
        first = rng.integers(2, size=(32, 32, 1), dtype=np.int8)
        side = np.concatenate((first, 1 - first), axis=-1)
        keys[i] = route[np.arange(32)[:, None], side]
        choice = (signs > 0) != (rng.random((32, 32)) < 0.2)
        actions[i] = side == choice[..., None]
    _equal("keys", bank["keys"], keys)
    _equal("actions", bank["actions"], actions)
    positive = (keys == route[:, 1, None]) == actions
    old = np.where(positive.sum((1, 3)) >= 32, 1, -1).astype(np.int8)
    _equal("old", bank["old"], old)
    order = np.tile(np.arange(32, dtype=np.int8), (n, 1))
    for row in order:
        rng.shuffle(row)
    _equal("order", bank["order"], order)

    change = rng.integers(32, size=(n, 2, 32)) < np.array([[1], [12]])
    errors = rng.integers(32, size=(n, 2, 32)) < np.array([[12], [1]])
    truth = np.where(change, -old[:, None], old[:, None])
    _equal("truth", bank["truth"], truth)
    first = np.where(change[:, ::-1], -truth, truth)
    second = np.where(errors, -truth, truth)
    mask = np.random.default_rng(976502).integers(2, size=(n, 32)).astype(bool)
    _equal("mask", bank["mask"], mask)
    cache = np.empty((n, 3, 2, 2, 32), np.int8)
    cache[:, :, :, 0] = first[:, None]
    cache[:, 0, :, 1] = second
    cache[:, 1, :, 1] = np.where(mask[:, None], first, second)
    cache[:, 2, :, 1] = first
    _equal("cache", bank["cache"], cache)

    rng = np.random.default_rng(976503)
    u = rng.integers(32, size=(n, 3))
    coin = rng.integers(2, size=n)
    linked = np.stack((u < 12, u < 1), axis=1)
    null = np.repeat(linked[np.arange(n), coin, None], 2, axis=1)
    faults = np.stack((linked, null, linked[:, ::-1]), axis=1)
    _equal("sentinel", bank["sentinel"], np.where(faults, -1, 1).astype(np.int8))


def _adaptive(plan, order, old, lookup):
    """Replay actions in priority order and marginalize site flips by integer masses."""
    table = _table(plan)
    rows = np.arange(len(order))
    site = np.empty((len(rows), 8), np.int8)
    copy = np.empty_like(site)
    reply = np.empty_like(site)
    groups = np.zeros(order.shape, np.uint8)
    for step in range(8):
        state = tuple((groups == k).sum(1) for k in range(1, 6))
        action = plan["actions"][1, table[state]]
        candidates = groups[rows[:, None], order] == action[:, None]
        if not candidates.any(axis=1).all():
            raise ValueError("Infeasible R9668 source policy")
        s = order[rows, candidates.argmax(axis=1)]
        r = (action != 0).astype(np.int8)
        y = lookup[rows, r, s]
        site[:, step], copy[:, step], reply[:, step] = s, r, y
        groups[rows, s] = np.where(r, action + 2, 1) + (y != old[rows, s])
    p, _ = posterior(groups)
    return site, copy, reply, np.where(p > 0.5, -old, old)


def _paths(bank, plan, n):
    shape = (n, 3, 2, 4)
    h, rate, twin, phase = np.indices(shape).reshape(4, -1)
    stale = (phase % 2).astype(bool)
    order, old = bank["order"][h], bank["old"][h]
    lookup = np.where(
        stale[:, None, None], bank["cache"][h, rate, twin], bank["truth"][h, twin, None]
    )
    for arm in range(5):
        if arm == 1:
            expected = _adaptive(plan, order, old, lookup)
        else:
            k = 8 if arm == 0 else 5
            site = order[:, :k]
            reply = np.take_along_axis(lookup[:, 0], site, axis=1)
            pred = old.copy()
            np.put_along_axis(pred, site, reply, axis=1)
            if arm:
                start = 32 + (arm - 2) * 3
                ids = np.arange(start, start + 3, dtype=np.int8)
                control = np.where(
                    stale[:, None], bank["sentinel"][h, arm - 2, twin], np.int8(1)
                )
                site = np.column_stack((np.broadcast_to(ids, control.shape), site))
                reply = np.column_stack((control, reply))
                reject = (control < 0).any(axis=1)
                pred[reject] = old[reject]
            expected = site, np.zeros_like(site), reply, pred
        for key, values in zip(
            ("site", "copy", "reply", "pred"), expected, strict=True
        ):
            _equal(
                f"arm {arm} {key}", bank[key][..., arm, :], values.reshape(*shape, -1)
            )


def verify(bank):
    """Validate a full captured bank against pinned R9329 and R9668 inputs."""
    n = 512
    shape = (n, 3, 2, 4, 5)
    for key, width in (("site", 8), ("copy", 8), ("reply", 8), ("pred", 32)):
        x = bank[key]
        if x.shape != (*shape, width) or x.dtype != np.int8:
            raise ValueError(f"Invalid {key} capture")
        _equal(f"{key} repair and rollback", x[:, :, :, :2], x[:, :, :, 2:])
    for key, dims in (("ns", (*shape, 2)), ("pages", (2,))):
        x = bank[key]
        if x.shape != dims or x.dtype != np.int64 or (x <= 0).any():
            raise ValueError(f"Invalid SQLite {key}")
    rng = np.random.default_rng(976504)
    schedule = np.tile(np.arange(5, dtype=np.int8), (n * 24, 1))
    for row in schedule:
        rng.shuffle(row)
    _equal("schedule", bank["schedule"], schedule.reshape(shape))
    _worlds(bank, history.read(9329)["route"], n)
    _paths(bank, policy.read(9668), n)

    unlinked = bank["pred"][:, :, :, 1, 3]
    _equal("unlinked twin choices", unlinked[:, :, 0], unlinked[:, :, 1])
    truth = bank["truth"]
    hits = (unlinked == truth[:, None]).sum(axis=2)
    baseline = (truth == bank["old"][:, None]).sum(axis=1)
    _equal(
        "unlinked paired hits per site",
        hits,
        np.broadcast_to(baseline[:, None], hits.shape),
    )
    return {
        "reproduced": True,
        "restored": True,
        "histories": n,
        "decisions": int(bank["schedule"].size),
        "queries": int(bank["site"].size),
        "queriesPerDecision": 8,
        "unlinkedPairedHitsEqualOld": True,
        "sqliteBytes": int(bank["pages"][0]) * int(bank["pages"][1]),
    }
