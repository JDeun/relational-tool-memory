"""Audit the packed new-site posterior by expanding every latent fault case."""

import numpy as np
from rtm_repair_memodayblindmirror_audit import _replay, _tables
from rtm_repair_memodaylatentgroup_audit import _array, _group, _rank
from rtm_repair_memodayplanlookup_audit import _prior

eq = np.testing.assert_array_equal


def _posterior(old, now, sites, masks):
    """Map 262 prior worlds and 35 causes per world to 256 observed words."""
    worlds, weights = _prior(old, now, sites, masks)
    source, rank, cause = np.indices((len(worlds), 7, 5)).reshape(3, -1)
    true_rows = worlds[source]
    replies = true_rows[:, sites]
    # All eight observations use code one. The eighth position is never stale.
    changed = cause == 0
    true_rows[changed, sites[rank[changed]]] *= -1
    wrong = np.isin(cause, (0, 1, 2))
    replies[wrong, rank[wrong]] *= -1
    index = (replies != old[sites]) @ (1 << np.arange(8))
    signed = np.zeros((256, 32), dtype=np.int64)
    np.add.at(signed, index, true_rows * weights[source, None])
    return np.where(signed == 0, old, np.sign(signed))


def check(bank, raw):
    """Verify the entire packed table and the four policies across all repairs."""
    episodes = _array(bank, "episodes", (128, 32, 32), np.int8)
    totals = _array(bank, "totals", (128, 2, 32), np.int64)
    tie = _array(bank, "tie", (128, 32), np.int64)
    truth = _array(bank, "truth", (128, 6, 32), np.int8)
    damage = _array(bank, "damage", (128,), np.int64)
    if not np.isin(episodes, (-1, 1)).all() or not np.isin(truth, (-1, 1)).all():
        raise ValueError("Invalid incident or original direction")
    eq(damage, np.random.default_rng(941601).integers(7, size=128))
    schedule = _array(raw, "runOrder", (128, 120), np.int64)
    order = _array(raw, "order", (128, 8), np.int64)
    group = _array(raw, "group", (128, 32), np.bool_)
    packed = _array(raw, "packed", (128, 256, 4), np.uint8)
    shape = (128, 6, 5, 4, 3)
    fields = {
        "first": _array(raw, "first", (*shape, 32), np.int8),
        "last": _array(raw, "last", shape, np.int64),
        "code": _array(raw, "code", shape, np.int64),
        "bit": _array(raw, "bit", shape, np.int64),
        "sign": _array(raw, "sign", (*shape, 32), np.int8),
    }
    rng = np.random.default_rng(941701)
    for i in range(128):
        eq(schedule[i], rng.permutation(120))
        learned = _group(episodes[i].astype(np.int64))
        eq(group[i], learned)
        old, now, ranked = _rank(totals[i], tie[i])
        sites = np.asarray(ranked)
        eq(order[i], sites)
        masks = np.stack((np.arange(32) < 16, learned))
        posterior = _posterior(old, now, sites, masks)
        decoded = np.unpackbits(packed[i], axis=1, bitorder="little")
        eq(decoded, posterior > 0, err_msg=f"Packed directions in history {i}")

        # R9407 independently reconstructs all physical bits, initial evidence,
        # fixed eighth queries, and both original policies' predictions.
        cache = _tables(truth[i], sites[damage[i]])
        partitions = np.stack((masks, ~masks), axis=1)
        previous = _replay(cache, 1, sites, 0, old, now, partitions)
        changed = cache[..., 1][..., sites] != (old[sites] > 0)
        word = np.packbits(changed, axis=-1, bitorder="little")[..., 0]
        for (key, array), baseline in zip(fields.items(), previous, strict=True):
            # Both posterior arms issue the same physical queries as arm zero.
            expected = baseline[:, :, [0, 2, 0, 0]]
            if key == "sign":
                expected[:, :, 2:] = posterior[word][:, :, None]
            eq(array[i], expected, err_msg=f"{key} in history {i}")
    for array in fields.values():
        eq(array[:, :, :, 2], array[:, :, :, 3])
        eq(array[:, :, 0, :, 0], array[:, :, 2, :, 0])
        eq(array[:, :, :, :, 0], array[:, :, :, :, 2])
