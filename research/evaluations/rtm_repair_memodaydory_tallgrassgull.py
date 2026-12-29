"""Intervene on all six bits to disambiguate causal and proxy readings."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_maplefordjay as c
import rtm_repair_memodaydory_pineduskfinch as m
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(196301001, 196301005)


def probe(seed, R, F, machine, blocks=48):
    # The instrument only returns realized responses. The bit stays clamped.
    gen = c.stream(seed, 2)

    def query(bits):
        p = machine(bits, gen.random(bits.shape[:2]))
        return (p.cumsum(2) < gen.random((*bits.shape[:2], 1))).sum(2)

    rank = np.argsort(-R, axis=2, kind="stable")[..., :2]
    gap = -np.diff(np.take_along_axis(R, rank, axis=2), axis=2).ravel()
    ix = np.argsort(-gap, kind="stable")[:8]

    def signed(bits):
        z = query(bits)
        return ((z == rank[..., 0]).astype(int) - (z == rank[..., 1])).ravel()[ix]

    stats = []
    for j in range(6):
        off, on = F.copy(), F.copy()
        off[..., j] = False
        on[..., j] = True
        stats.append(np.mean([(signed(off) - signed(on)) * 0.5 for _ in range(blocks)]))
    return np.array(stats)


def decide(score, n=384):
    order = np.argsort(-abs(score), kind="stable")
    r = np.sqrt(2 * np.log(12 / 0.05) / n)
    return order[0] if abs(score[order[0]]) - abs(score[order[1]]) > 2 * r else None


def active(seed, R, F, Y, machine):
    fits, ids = c.candidates(R, F, Y)
    score = probe(seed, R, F, machine)
    j = decide(score)
    pool = fits[0][2]
    return (
        (0 if j is None else j),
        ((pool,) * 3 if j is None else fits[j]),
        {
            "discovery": [
                int(j is not None),
                int(j == ids[0]),
                int(j in ids),
                576 * F.shape[0] * F.shape[1],
            ]
        },
    )


def assemble(seed, k, env, method=active):
    old = c.simulator(seed, k, True, env)
    j, params, info = method(seed, *old)
    ob, baseline, _ = c.passive(seed, *old)
    R, F, law = c.simulator(seed, k, False, env)
    S = c.shift.predict(R, F[..., j], params)
    return (
        S,
        law,
        {
            "plain": R,
            "pooled": m.layer(R, params[2]),
            "swapped": c.shift.predict(R, ~F[..., j], params),
            "observed": c.shift.predict(R, F[..., ob], baseline),
        },
    ), info


def experiment(seed, k, trained, n, env):
    log = {}

    def build(z, i):
        bundle, info = assemble(z, i, env)
        log.update(info)
        return bundle

    with patch.object(m.initial_policy.base, "table", c.isolated.first):
        return m.trial(seed, k, trained, n, builder=build, diagnostic=lambda *args: log)


def trial(seed, k, trained, n=256):
    return experiment(seed, k, trained, n, "stable")


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
