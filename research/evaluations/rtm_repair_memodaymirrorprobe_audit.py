"""R9403. Rebuild paired cache contents, fixed interventions and rollback."""

import numpy as np
import rtm_repair_memodayuniquereply_audit as strict
from rtm_repair_memodaylatentgroup_audit import _array, _group, _rank
from rtm_repair_memodayprobeagain_audit import _decide

eq = np.testing.assert_array_equal


def _cache(truth, damaged):
    """Physical bits by world, cause, phase, site, and code index."""
    bits = (truth[:, None, None, :, None] > 0) == np.arange(2)
    table = np.broadcast_to(bits, (6, 3, 3, 32, 2)).copy()
    # A changed relation survives repair. Stale cache entries reappear on rollback.
    table[:, 0, :, damaged, :] ^= True
    table[:, 1, ::2, damaged, 1] ^= True
    table[:, 2, ::2, damaged, :] ^= True
    eq(table[:, 0, 0], table[:, 2, 0])
    eq(table[:, 1, 1], table[:, 2, 1])
    eq(table[:, :, 0], table[:, :, 2])
    return table


def _plan(prefix, sites, random, old, recent, masks):
    """Use the common seven replies alone to fix all four actions."""
    choices = strict._last(prefix, sites, random, old, recent, masks)
    # R9359 reports the random repeat before the targeted repeat.
    final = choices[:, [0, 2, 2, 1]]
    mirror = (final != sites[7]) & (np.arange(4) >= 2)
    return final, (~mirror).astype(np.int64)


def check(bank, raw):
    """Verify every observed address, bit, decision and intervention counterfactual."""
    episodes = _array(bank, "episodes", (128, 32, 32), np.int8)
    totals = _array(bank, "totals", (128, 2, 32), np.int64)
    tie = _array(bank, "tie", (128, 32), np.int64)
    truth = _array(bank, "truth", (128, 6, 32), np.int8)
    damage = _array(bank, "damage", (128,), np.int64)
    if not np.isin(episodes, (-1, 1)).all() or not np.isin(truth, (-1, 1)).all():
        raise ValueError("Expected signed incidents and original directions")
    shape = (128, 6, 3, 4, 3)
    order = _array(raw, "order", (128, 8), np.int64)
    group = _array(raw, "group", (128, 32), np.bool_)
    schedule = _array(raw, "runOrder", (128, 72), np.int64)
    random = _array(raw, "random", (128,), np.int64)
    first = _array(raw, "first", (*shape, 32), np.int8)
    last = _array(raw, "last", shape, np.int64)
    code = _array(raw, "code", shape, np.int64)
    bit = _array(raw, "bit", shape, np.int64)
    sign = _array(raw, "sign", (*shape, 32), np.int8)
    for clock in ("wall", "cpu"):
        if (_array(raw, clock, shape[:-1], np.int64) <= 0).any():
            raise ValueError(f"Invalid {clock} timing")
    eq(damage, np.random.default_rng(940001).integers(7, size=128))
    eq(random, np.random.default_rng(940102).integers(7, size=128))
    rng = np.random.default_rng(940101)
    institution = np.arange(32) < 16
    world, cause, _, phase = np.indices(shape[1:])
    for i in range(128):
        eq(schedule[i], rng.permutation(72))
        learned = _group(episodes[i].astype(np.int64))
        eq(group[i], learned)
        masks = np.array([[institution, ~institution], [learned, ~learned]])
        old, recent, ranked = _rank(totals[i], tie[i])
        sites = np.asarray(ranked)
        eq(order[i], sites)
        table = _cache(truth[i], sites[damage[i]])

        initial = np.zeros((6, 3, 3, 32), dtype=np.int8)
        initial[..., sites[:7]] = np.where(table[..., sites[:7], 1], 1, -1)
        evidence = np.broadcast_to(initial[:, :, None], first[i].shape)
        eq(first[i], evidence)
        prefix = initial[:, 0, 0]
        eq(initial[:, :, 0], np.broadcast_to(prefix[:, None], (6, 3, 32)))
        address, choice = _plan(prefix, sites, random[i], old, recent, masks)
        addr = np.broadcast_to(address[:, None, :, None], shape[1:])
        key = np.broadcast_to(choice[:, None, :, None], shape[1:])
        eq(last[i], addr)
        eq(code[i], key)
        answer = table[world, cause, phase, addr, key]
        eq(bit[i], answer)
        # A physical bit equal to the selected code denotes a positive relation.
        reply = np.where(answer == key, 1, -1)
        observed = evidence.copy()
        np.put_along_axis(observed, addr[..., None], reply[..., None], axis=-1)
        eq(sign[i], _decide(observed, old, recent, masks))

    for array in (first, last, code, bit, sign):
        eq(array[:, :, 0, :, 0], array[:, :, 2, :, 0])
        eq(array[:, :, :, :, 0], array[:, :, :, :, 2])
    eq(sign[:, :, 0, 1, 0], sign[:, :, 0, 2, 0])
