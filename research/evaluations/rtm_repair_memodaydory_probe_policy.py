"""Learn a two-call diagnostic plan from historical traces only."""

import numpy as np
import rtm_repair_memodaydory_probe_exact as exact

PLANS = ("adaptive", "fixed", "greedy", "balanced", "direct")
ARMS = (*PLANS, "history", "old", "zero", "abstain")
BITS = 1 << np.arange(5)


def signature(p):
    p = np.asarray(p)
    if p.shape[-1:] != (5,) or not np.isin(p, [0, 1]).all():
        raise ValueError("Need five observed bits")
    return p @ BITS


def frequency(p, history):
    ids = signature(p)
    if not np.array_equal(np.sort(ids), np.arange(32)):
        raise ValueError("Calibration should include all response signatures once")
    return np.bincount(signature(history), minlength=32)[ids] + 1


def _error(tally):
    positive = tally[..., 1:]
    return np.minimum(positive, tally[..., :1] - positive).sum(-1)


def _fit(p, y, w):
    # Axes: first probe, first response, second probe, second response,
    # [mass, five positive counts]. Repeating a probe is disallowed.
    indicators = (p.T[:, None, :] == np.arange(2)[None, :, None]).astype(np.int64)
    stats = np.column_stack((w, w[:, None] * y))
    first = indicators @ stats
    joint = (indicators[:, :, None, None, :] * indicators[None, None, :, :]) @ stats
    second = _error(joint).sum(-1)
    split = np.abs(joint[:, :, :, 0, 0] - joint[:, :, :, 1, 0])
    for k in range(5):
        second[k, :, k] = split[k, :, k] = int(w.sum()) * 10 + 1
    best = second.argmin(-1)
    a = second.min(-1).sum(-1).argmin()
    f, g = np.unravel_index(second.sum(1).argmin(), (5, 5))
    u = _error(first).sum(1).argmin()
    v = np.abs(first[:, 0, 0] - first[:, 1, 0]).argmin()
    trees = np.array(
        [(a, *best[a]), (f, g, g), (u, *best[u]), (v, *split[v].argmin(-1))],
        dtype=np.int64,
    )
    leaves = np.stack([np.stack((joint[i, 0, j], joint[i, 1, k])) for i, j, k in trees])
    return trees, leaves, stats.sum(0)


def learn(p, y, w):
    p, y, w = map(np.asarray, (p, y, w))
    if (
        p.shape != (32, 5)
        or y.shape != p.shape
        or w.shape != (32,)
        or not np.isin(y, [0, 1]).all()
        or not np.isin(p, [0, 1]).all()
    ):
        raise ValueError("Invalid calibration")
    if w.dtype.kind not in "iu" or not ((w >= 1) & (w <= 4096)).all():
        raise ValueError("Invalid mass")
    trees, leaves, prior = _fit(
        p.astype(np.int64), y.astype(np.int64), w.astype(np.int64)
    )
    scores = exact.plans(p, y, w)
    direct = min(scores, key=lambda tree: (scores[tree], tree))
    count = np.empty((2, 2, 6), dtype=np.int64)
    for x in range(2):
        for z in range(2):
            m, pos = exact.summarize(p, y, w, ((direct[0], x), (direct[1 + x], z)))
            count[x, z] = m, *pos
    return np.vstack((trees, direct)), np.concatenate((leaves, count[None])), prior


def decide(tally):
    if (
        not (tally[..., 0] > 0).all()
        or (tally < 0).any()
        or (tally[..., 1:] > tally[..., :1]).any()
    ):
        raise ValueError("Invalid tally")
    diff = 2 * tally[..., 1:] - tally[..., :1]
    return np.where(diff == 0, -1, diff > 0).astype(np.int8)


def diagnose(trees, leaves, prior, old, observe):
    # Only the selected bit crosses the interface. No labels, seed, future
    # settings or other policies' replies are supplied to a branch.
    traces = np.empty((len(PLANS), 2, 2), dtype=np.int8)
    tallies = np.empty((len(ARMS), 6), dtype=np.int64)
    for j, (first, zero, one) in enumerate(trees):
        if first in (zero, one) or not all(0 <= n < 5 for n in (first, zero, one)):
            raise ValueError("Invalid plan")
        x = observe(int(first))
        if not isinstance(x, (int, np.integer, np.bool_)) or x not in (0, 1):
            raise ValueError("Invalid observation")
        x = int(x)
        second = one if x else zero
        z = observe(int(second))
        if not isinstance(z, (int, np.integer, np.bool_)) or z not in (0, 1):
            raise ValueError("Invalid observation")
        z = int(z)
        traces[j] = ((first, x), (second, z))
        tallies[j] = leaves[j, x, z]
    tallies[len(PLANS) :] = [prior, (1, *old), (1, 0, 0, 0, 0, 0), (2, 1, 1, 1, 1, 1)]
    return traces, tallies, decide(tallies)
