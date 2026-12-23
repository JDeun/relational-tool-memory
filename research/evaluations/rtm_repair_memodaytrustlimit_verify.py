"""R9385. Exhaustively audit paired decisions and address-level ceilings."""

import numpy as np
import rtm_repair_memodaytrustlimit_data as m
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaylatentgroup_audit import _array

eq = np.testing.assert_array_equal


def _decisions(scores, data):
    inside, direct = scores[:, 0], scores[:, 8]
    shape = (2, 2, 5, 16, 16)
    if inside.shape != shape or not np.isfinite([inside, direct]).all():
        raise ValueError("Unexpected paired score layout")
    delta = _array(data, "delta", shape, np.float64)
    protected = _array(data, "protected", shape, np.bool_)
    flip = _array(data, "flip", shape, np.bool_)
    eq(delta, inside - direct)
    eq(protected, np.abs(delta) < np.abs(direct))
    eq(flip, (inside <= 0) != (direct <= 0))
    if np.any(flip & protected):
        raise ValueError("A protected prediction changed sign")
    return inside > 0, direct > 0


def _audit(internal, direct, facts, sign, level, truth, saved):
    counts = np.zeros((5, 2, 2, 5, 4), np.int64)
    limits = np.zeros((128, 6, 5, 4), np.int64)
    hits = np.zeros((2, 128, 6, 5), np.int64)
    phase = np.arange(5)
    for context, labels in enumerate(facts):
        # Payoff for each possible true source, common action and question.
        target = labels.T[:, None, :]
        a = internal[:, :, context].reshape(10, 16) == target
        b = direct[:, :, context].reshape(10, 16) == target
        outcome = 2 * a + b
        different = labels[:, 0] != labels[:, 1]
        payoff = a.astype(np.int64) - b
        total = payoff.sum(-1)
        same_side = np.maximum.reduce([total[:, j::5] for j in range(5)])
        best_address = same_side.max(1)
        best_item = payoff.max(1).sum(1)
        for addr in (context, context + 16):
            actual = (truth[:, :, addr, None] < 0).astype(int)
            side = (sign[..., addr] < 0).astype(int)
            tier = level[..., addr].astype(int) - 4
            chosen = 5 * side + tier
            obs = outcome[actual, chosen]
            hits[0] += (obs >= 2).sum(-1)
            hits[1] += (obs % 2).sum(-1)
            limits[..., 0] += total[actual, chosen]
            limits[..., 1] += same_side[actual, side]
            limits[..., 2] += best_address[actual]
            limits[..., 3] += best_item[actual]
            # Encode the five axes as a single nonnegative histogram index.
            group = 4 * phase + (side == actual)
            key = 5 * (group[..., None] + 2 * different) + tier[..., None]
            bins = np.bincount((4 * key + obs).ravel(), minlength=counts.size)
            counts += bins.reshape(counts.shape)
    eq(hits, saved)
    eq(limits[..., 0], hits[0] - hits[1])
    eq(limits[:, :, 1], limits[:, :, 4])
    eq(counts[1], counts[4])
    eq(counts.sum((1, 2, 3, 4)), 128 * 6 * 512)
    if (np.diff(limits, axis=-1) < 0).any():
        raise ValueError("Relaxing the action constraint reduced the upper bound")
    return counts, limits


def report():
    internal, direct = _decisions(m.pair.read(9368)["scores"], m.read(9383))
    facts = _labels(m.pair.read(9365)["index"], 936501).reshape(16, 16, 2)
    saved = m.pair.read(9369)["hits"]
    trust = m.log.read(9363)
    sign = _array(trust, "sign", (128, 6, 5, 32), np.int8)
    level = _array(trust, "level", sign.shape, np.int8)
    truth = _array(m.log.read(9361), "truth", (128, 6, 32), np.int8)
    if (
        not np.isin(sign, (-1, 1)).all()
        or not np.isin(truth, (-1, 1)).all()
        or not np.isin(level, np.arange(4, 9)).all()
    ):
        raise ValueError("Invalid source or confidence")
    for value in (sign, level):
        eq(value[:, :, 1], value[:, :, 4])
    result = m.read(9384)
    counts = _array(result, "counts", (2, 5, 2, 2, 5, 4), np.int64)
    bounds = _array(result, "bounds", (2, 128, 6, 5, 4), np.int64)
    for i in range(2):
        observed, limits = _audit(
            internal[i], direct[i], facts, sign, level, truth, saved[i, [0, 8]]
        )
        eq(counts[i], observed)
        eq(bounds[i], limits)
    trials = 128 * 6 * 3
    sums = bounds[:, :, :, :3].sum((1, 2, 3))
    eq(_array(result, "mean", (2, 4), np.float64), sums / trials)
    limited = sums[:, 1:] < 8 * trials
    eq(_array(result, "limited", limited.shape, np.bool_), limited)
    return {
        "run": 9385,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9361, 9363, 9365, 9368, 9369, 9383, 9384)],
        "layout": "Rebuilt margin masks, outcomes, reversals and three oracle ceilings.",
    }, {"reproduced": np.asarray(True), "limited": limited}


if __name__ == "__main__":
    m.io.save(m.file(9385, "verify"), *report())
