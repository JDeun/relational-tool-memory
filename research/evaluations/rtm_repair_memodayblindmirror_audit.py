"""R9407. Replay two initial code choices and the five paired cache causes."""

import numpy as np
from rtm_repair_memodaylatentgroup_audit import _array, _group, _rank
from rtm_repair_memodaymirrorprobe_audit import _cache, _plan
from rtm_repair_memodayprobeagain_audit import _decide

eq = np.testing.assert_array_equal


def _tables(truth, damaged):
    original = _cache(truth, damaged)
    # Exchanging the physical codes also complements their response bits.
    stale_zero = ~original[:, 1:2, ..., ::-1]
    clean = np.broadcast_to(original[:, 1:2, 1:2], stale_zero.shape)
    table = np.concatenate((original, stale_zero, clean), axis=1)
    eq(table[:, 3, 0, damaged, 0], ~table[:, 4, 0, damaged, 0])
    eq(table[:, 3, :, :, 1], table[:, 4, :, :, 1])
    eq(table[:, 3, 1], table[:, 4, 1])
    return table


def _replay(table, start, sites, random, old, recent, masks):
    # Normalized prefix by world, cause, phase and site. Fix the final query
    # from the first phase alone, even if the repair changes that prefix.
    prefix = np.zeros((6, 5, 3, 32), np.int8)
    bits = table[..., start][..., sites[:7]]
    prefix[..., sites[:7]] = np.where(bits == start, 1, -1)
    address, choice = _plan(
        prefix[:, :, 0].reshape(30, 32), sites, random, old, recent, masks
    )
    shape = (6, 5, 4, 3)
    last = np.broadcast_to(address.reshape(6, 5, 4, 1), shape)
    # R9403 uses 1 to keep the starting code and 0 to inspect its complement.
    code = np.broadcast_to((choice == start).reshape(6, 5, 4, 1), shape).astype(int)
    world, cause, _, phase = np.indices(shape)
    bit = table[world, cause, phase, last, code]
    first = np.broadcast_to(prefix[:, :, None], (*shape, 32))
    evidence = first.copy()
    reply = np.where(bit == code, 1, -1)
    np.put_along_axis(evidence, last[..., None], reply[..., None], axis=-1)
    return first, last, code, bit, _decide(evidence, old, recent, masks)


def check(bank, raw):
    """Verify the independent schedule, fixed probes, symmetry and rollback."""
    episodes = _array(bank, "episodes", (128, 32, 32), np.int8)
    totals = _array(bank, "totals", (128, 2, 32), np.int64)
    tie = _array(bank, "tie", (128, 32), np.int64)
    truth = _array(bank, "truth", (128, 6, 32), np.int8)
    damage = _array(bank, "damage", (128,), np.int64)
    if not np.isin(episodes, (-1, 1)).all() or not np.isin(truth, (-1, 1)).all():
        raise ValueError("Invalid signed incidents or current directions")
    shape = (128, 6, 5, 8, 3)
    order = _array(raw, "order", (128, 8), np.int64)
    group = _array(raw, "group", (128, 32), np.bool_)
    schedule = _array(raw, "runOrder", (128, 240), np.int64)
    random = _array(raw, "random", (128,), np.int64)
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
    eq(damage, np.random.default_rng(940401).integers(7, size=128))
    eq(random, np.random.default_rng(940502).integers(7, size=128))
    rng = np.random.default_rng(940501)
    institution = np.arange(32) < 16
    for i in range(128):
        eq(schedule[i], rng.permutation(240))
        learned = _group(episodes[i].astype(np.int64))
        eq(group[i], learned)
        masks = np.array([[institution, ~institution], [learned, ~learned]])
        old, recent, ranked = _rank(totals[i], tie[i])
        sites = np.asarray(ranked)
        eq(order[i], sites)
        table = _tables(truth[i], sites[damage[i]])
        for start, arms in ((1, slice(0, 4)), (0, slice(4, 8))):
            expected = _replay(table, start, sites, random[i], old, recent, masks)
            for (key, rows), values in zip(fields.items(), expected, strict=True):
                eq(rows[i, :, :, arms], values, err_msg=f"{key}, history {i}")

    for key, rows in fields.items():
        eq(rows[:, :, 0, :, 0], rows[:, :, 2, :, 0])
        eq(rows[:, :, :, :, 0], rows[:, :, :, :, 2])
        swapped = np.take(rows[:, :, :, 4:], [0, 3, 2, 1, 4], axis=2)
        eq(rows[:, :, :, :4], 1 - swapped if key in ("bit", "code") else swapped)
    clean_or_shared = np.take(fields["sign"], [0, 2, 4], axis=2)
    for offset in (0, 4):
        eq(
            clean_or_shared[..., offset + 1, :, :],
            clean_or_shared[..., offset + 2, :, :],
        )
