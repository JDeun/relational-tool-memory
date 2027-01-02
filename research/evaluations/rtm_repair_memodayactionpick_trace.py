"""Replay R9256–57 independently from seeded worlds and frozen posterior tables."""

import numpy as np
from rtm_repair_memodaydemand_trace import _values
from rtm_repair_memodaywal_audit import _tables

eq = np.testing.assert_array_equal


def _layout(public, raw):
    cases = (64, 4, 64)
    paths = (*cases, 7)
    for key, shape in (
        ("history", (64, 31, 32)),
        ("weight", (64, 32)),
        ("order", (64, 32)),
        ("limit", (6, 32)),
    ):
        if public[key].shape != shape or public[key].dtype.kind not in "iu":
            raise ValueError(f"Invalid public {key}")
    for key, shape in (
        ("change", (*cases, 32)),
        ("early", (*cases, 32)),
        ("decision", (*paths, 32)),
    ):
        if raw[key].shape != shape or raw[key].dtype.kind not in "biu":
            raise ValueError(f"Invalid reversal array {key}")
    for key, shape in (
        ("calls", paths),
        ("sequence", paths),
        ("choice", (64, 7, 256)),
        ("sites", (*paths, 9)),
        ("bits", (*paths, 9)),
    ):
        if raw[key].shape != shape or raw[key].dtype != np.int8:
            raise ValueError(f"Invalid trace array {key}")
    for key, shape in (("wall", paths), ("cpu", paths), ("build", (64, 7))):
        t = raw[key]
        if t.shape != shape or t.dtype != np.int64 or np.any(t <= 0):
            raise ValueError(f"Expected positive int64 nanoseconds for {key}")
    eq(raw["calls"], 4)
    rng = np.random.default_rng(925704)
    sequence = np.stack([rng.permutation(7) for _ in range(64 * 4 * 64)])
    eq(raw["sequence"], sequence.reshape(paths))


def _world(i, public):
    """Recover rank order directly from the latent positions used to draw history."""
    seed = 9257000 + i
    rng = np.random.default_rng(seed)
    pos = rng.permutation(32)
    cuts = rng.permutation(np.arange(1, 32))
    flip = rng.integers(2, size=(31, 1))
    eq(public["history"][i], (pos >= cuts[:, None]) ^ flip)
    order = np.argsort(pos if pos[0] >= 16 else -pos)
    eq(public["order"][i], order)
    priority = np.random.default_rng([925703, i]).permutation(32)
    weight = np.ones(32, np.int64)
    weight[priority[:4]] = 9
    eq(public["weight"][i], weight)

    levels = np.arange(1, 33)[:, None]
    line = pos >= levels
    one = line.copy()
    one[np.arange(32), rng.integers(32, size=32)] ^= True
    shuffled = rng.permutation(32) >= levels
    two = line.copy()
    exception = np.random.default_rng([seed, 2])
    for row in two:
        row[exception.choice(32, 2, replace=False)] ^= True
    half = np.stack((line, one, shuffled, two))
    return order, weight, np.concatenate((half, ~half), axis=1)


def _choices(gain, seen, demand, limit):
    """Check all 256 leaves, including histories that the live queries missed."""
    effective = [demand]
    for cap in limit:
        effective.append(demand * cap if cap.any() else demand)
    # Keep one matrix-vector reduction per policy for the 12-place tie rule.
    choices = []
    for weights in effective:
        value = np.round(gain @ weights, 12)
        value[seen] = -np.inf
        choices.append(value.argmax(axis=1))
    selected = np.stack(choices)
    eq(seen[np.arange(256), selected], False)
    return selected


def _replay(i, raw, order, change, ranks, choices, table, plan):
    # The independent dispatch tree indexes replies least significant bit first.
    # Determine each batch using only replies from earlier SQL calls.
    word = np.zeros((4, 64), int)
    for start, end in ((0, 3), (3, 6), (6, 8)):
        address = order[ranks[word, start:end]]
        reply = np.take_along_axis(change, address, axis=-1)
        word += reply @ (1 << np.arange(start, end))
    first = order[ranks[word]]
    replies = np.take_along_axis(change, first, axis=-1)
    code = replies @ (1 << np.arange(7, -1, -1))
    eq(replies, table["bits"][code])
    early = np.round(table["posterior"][code], 12) > 0.5
    eq(raw["early"][i][..., order], early)
    eq(np.take_along_axis(raw["early"][i], first, axis=-1), replies)

    # The seven policies share eight queries but each gets its own ninth reply.
    rank = choices.T[code]
    last = order[rank]
    bit = np.take_along_axis(change, last, axis=-1).astype(int)
    sites, bits = raw["sites"][i], raw["bits"][i]
    eq(sites[..., :8], np.broadcast_to(first[..., None, :], sites[..., :8].shape))
    eq(bits[..., :8], np.broadcast_to(replies[..., None, :], bits[..., :8].shape))
    eq(sites[..., 8], last)
    eq(bits[..., 8], bit)
    updated = plan["after"][code[..., None], rank, bit]
    decision = raw["decision"][i]
    eq(decision[..., order], np.round(updated, 12) > 0.5)
    eq(np.take_along_axis(decision, sites, axis=-1), bits)


def validate(public, raw, policy, table, plan, gain):
    """Audit demand, sensitivity, every query and resulting source decision."""
    _layout(public, raw)
    pred = policy["pred"][0, [0, 5, 3, 4, 6, 7]]
    if pred.shape != (6, 2, 64, 4) or not np.isin(pred, [0, 1]).all():
        raise ValueError("Expected six readers with paired binary predictions")
    if "scores" in policy:
        eq(policy["pred"], policy["scores"] > 0)
    limit = 2 * np.count_nonzero(pred[:, 0] != pred[:, 1], axis=-1).reshape(
        6, 32, 2
    ).sum(-1)
    eq(public["limit"], limit)
    seen = _values(table, plan, {"gain": gain})
    ranks = _tables()[0][0]
    bits = table["bits"]
    eq(bits @ (1 << np.arange(7, -1, -1)), np.arange(256))
    eq(ranks[bits @ (1 << np.arange(8))], table["ranks"])
    for i in range(64):
        order, weight, change = _world(i, public)
        eq(raw["change"][i], change)
        choices = _choices(gain, seen, weight[order], limit[:, order])
        eq(raw["choice"][i], choices)
        _replay(i, raw, order, change, ranks, choices, table, plan)
