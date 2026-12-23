"""Independently recover signed evidence, eight probes and five trust decisions."""

import numpy as np

eq = np.testing.assert_array_equal


def _array(data, name, shape, dtype):
    a = data[name]
    if not isinstance(a, np.ndarray) or a.shape != shape or a.dtype != dtype:
        raise ValueError(f"Unexpected {name} layout")
    return a


def _worlds(bank):
    old = _array(bank, "oldTruth", (128, 32), np.int8)
    affected = _array(bank, "affected", (128, 32), np.bool_)
    truth = _array(bank, "truth", (128, 4, 32), np.int8)
    if not np.isin(old, (-1, 1)).all() or not np.isin(truth, (-1, 1)).all():
        raise ValueError("Expected binary source directions")
    eq(affected.reshape(128, 2, 16).sum(-1), 8)
    changes = truth != old[:, None]
    eq(changes[:, 0], affected)
    eq(changes[:, 1], False)
    if np.any(changes[:, 2:] & ~affected[:, None]):
        raise ValueError("Unexpected change outside the affected addresses")
    # Exactly one institution changes in the split world, at every affected site.
    counts = changes[:, 3].reshape(128, 2, 16).sum(-1)
    eq(np.sort(counts, axis=1), np.tile([0, 8], (128, 1)))
    return truth


def _evidence(bank):
    packed = _array(bank, "packed", (128, 4096, 4), np.uint8)
    totals = _array(bank, "totals", (128, 3, 2, 32), np.int64)
    expected = np.empty_like(totals)
    for stream, data in enumerate(packed):
        # Decode one history at a time. Convert counts to signed sums in int64.
        positive = np.unpackbits(data, axis=-1, bitorder="big")
        expected[stream, :, 1] = 2 * positive[-8:].sum(0, dtype=np.int64) - 8
        for size, n in enumerate((16, 256, 4096)):
            expected[stream, size, 0] = 2 * positive[-n:].sum(0, dtype=np.int64) - n
    eq(totals, expected)
    recent = expected[:, :, 1]
    prior = np.where(expected[:, :, 0] >= recent, 1, -1).astype(np.int8)
    latest = np.where(recent == 0, prior, np.sign(recent)).astype(np.int8)
    ranks = _array(bank, "tie", (128, 32), np.int64)
    order = np.empty((128, 3, 8), np.int64)
    for i, rank in enumerate(ranks):
        if len(set(rank)) != 32:
            raise ValueError("Repeated tie rank")
        for j in range(3):
            priorities = zip(
                prior[i, j] == latest[i, j], -abs(recent[i, j]), rank, strict=True
            )
            keys = list(priorities)
            order[i, j] = sorted(range(32), key=keys.__getitem__)[:8]
    return prior[:, :, None], latest[:, :, None], order


def check(bank, live, decisions):
    """Verify the probes before using them as the sole live signals for decisions."""
    truth = _worlds(bank)
    prior, latest, order = _evidence(bank)
    eq(_array(live, "order", (128, 3, 8), np.int64), order)
    selected = np.zeros((128, 3, 32), bool)
    np.put_along_axis(selected, order, True, axis=-1)
    probe = np.where(selected[:, :, None], truth[:, None], 0)
    eq(_array(live, "probe", (128, 3, 4, 32), np.int8), probe)

    # On a disagreement, each verified address contributes +1 or -1 to switching.
    # Unobserved addresses and agreements abstain for all three voting policies.
    votes = np.where(prior != latest, probe * latest, 0)
    global_switch = votes.sum(axis=-1, keepdims=True) > 0
    groups = votes.reshape(128, 3, 4, 2, 16)
    margin = groups.sum(-1)
    local_switch = np.repeat(margin > 0, 16, axis=-1)
    unanimous = (margin >= 2) & (margin == np.count_nonzero(groups, axis=-1))
    decisions_by_rule = (
        prior,
        latest,
        np.where(global_switch, latest, prior),
        np.where(local_switch, latest, prior),
        np.where(np.repeat(unanimous, 16, axis=-1), latest, prior),
    )
    sign = _array(decisions, "sign", (128, 3, 4, 5, 32), np.int8)
    for rule, choice in enumerate(decisions_by_rule):
        expected = np.where(selected[:, :, None], probe, choice)
        eq(sign[:, :, :, rule], expected, err_msg=f"Trust rule {rule}")
