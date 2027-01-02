"""Estimate early and deferred utility conditional on pair-level features."""

import json

import numpy as np
import rtm_repair_memodaydory_ashenridgerail as dp
from rtm_repair_memodaydory_ashenridgerail import a, base, d, f, h, s, t

SEEDS = range(190101001, 190101005)


def strata(st):
    _w, u, _p, (m, P, Q), loc = st
    ix = loc, np.arange(len(u))
    strength = abs(Q[ix] - m * P[ix])
    return 2 * (u.reshape(-1, 2).max(1) >= 0.78).astype(int) + (
        strength.reshape(-1, 2).max(1) >= 0.25
    )


def late_value(stats, allowed, fee):
    r, p, v = stats
    peer = np.arange(len(r)) ^ 1
    best = (p * v).sum(2).max(1) - r
    x = np.where(
        allowed[peer, None, None], np.maximum(0, v * best[peer, None, None] - fee), 0.0
    )
    net = (p * (v * r[peer, None, None] + x)).sum(2).max(1) - fee
    return np.maximum(
        0, np.where(allowed, net, -np.inf).reshape(-1, 2).max(1) - r[::2] * r[1::2]
    )


def train(seed, k, trained, est, n=256):
    dev = d.job(seed + 5000, k, n)
    R, _ = base.table(seed, k)
    S, _ = d.graph(seed + 7000, k, 0.12)
    st = s.start(dev, trained)
    w, u, _p, _rows, q = st
    _, v, _ = s.finish(dev, trained, st, np.full(len(u), 3))
    paths = h.project(v, trained[1][2], S)
    safe = f.certificate(u, R)
    active = t.active(u, dev.size)
    count = active.reshape(-1, 2).sum(1)
    group = strata(st)
    r, p0, b = dp.probability(w, trained[0], paths, np.zeros_like(u))
    instant = np.where(active, (p0 * b).sum(2)[np.arange(len(u)), q], r)
    gain = instant[::2] * instant[1::2] - r[::2] * r[1::2]
    table = np.zeros((2, 2, 4), bool)
    for j, fail in enumerate((0.0, 0.2)):
        stats = dp.probability(w, est, paths, np.full(len(u), fail))
        for i, fee in enumerate((0.0015, 0.0075)):
            l = late_value(stats, active & ~f.certificate(u, S), fee)
            adv = 0.75 * (gain - l) - fee * count
            for m in range(4):
                ix = safe[::2] & (group == m) & (count > 0)
                table[i, j, m] = bool(ix.any() and adv[ix].mean() > 0)
    return table.tolist()


def decide(st, safe, fee, fail, table):
    ix = (fee[::2] > 0.003).astype(int), (fail[::2] > 0).astype(int), strata(st)
    return ~safe | np.repeat(np.asarray(table)[ix], 2)


def trial(seed, k, trained, n=256):
    def initial(st, safe, fee, fail, est):
        return decide(st, safe, fee, fail, train(seed, k, trained, est))

    return dp.trial(seed, k, trained, n, initial=initial)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
