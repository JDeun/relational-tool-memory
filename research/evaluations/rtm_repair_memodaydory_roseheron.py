"""Estimate a site from repeated interventions, then test address risks exactly over its tree."""

import json
from functools import cache
from random import Random

import numpy as np
import rtm_repair_memodaydory_tuftedjay as t
from rtm_repair_memodaydory_brownwren import H

SEEDS = range(47101001, 47101005)
LAWS = (
    (0.25, 0.25, 0.125),
    (0.125, 0.25, 0.25),
    (0.25, 0.125, 0.875),
    (0.125, 0.125, 0.5),
)


def reports(rng, law, n):
    a, b, d = law

    def row():
        k = rng.randrange(2)
        j = k ^ int(rng.random() < d)
        return [
            1 - 2 * (m ^ int(rng.random() < p))
            for m, p in ((k, a), (k, a), (j, b), (j, b))
        ]

    return np.array([row() for _ in range(n)])


def fit(x):
    a, b, c, d = x.T

    def strength(y):
        return float(np.sqrt(np.clip(np.mean(y), 1 / 64, 49 / 64)))

    s = strength(a * b)
    z = strength(c * d)
    rho = float(np.clip(np.mean((a + b) * (c + d)) / (4 * s * z), -1.0, 1.0))
    return (1 - s) / 2, (1 - z) / 2, (1 - rho) / 2


def root(law):
    d = law[2]
    return tuple((d if i != j else 1 - d) * 0.5 for i, j in H)


def advance(p, law, a, b):
    return tuple(
        v * (law[a] if k[a] != b else 1 - law[a]) for v, k in zip(p, H, strict=True)
    )


def pick(p):
    return (
        int(p[2] + p[3] > p[0] + p[1] + 1.0e-14),
        int(p[1] + p[3] > p[0] + p[2] + 1.0e-14),
    )


def errors(p, k):
    return [sum(v for v, h in zip(p, H, strict=True) if k[a] != h[a]) for a in (0, 1)]


def evaluate(world, law):
    @cache
    def solve(hist):
        p = root(law)
        for i, n in enumerate(hist):
            for _ in range(n):
                p = advance(p, law, i // 2, i % 2)
        best = (0.5 * sum(errors(p, pick(p))), -1)
        if sum(hist) < 6:
            for a in (0, 1):
                val = sum(p) * (1 + a) / 64 + sum(
                    solve(increment(hist, a, b))[0] for b in (0, 1)
                )
                if val < best[0] - 1.0e-14:
                    best = (val, a)
        return *best, pick(p)

    def increment(hist, a, b):
        return tuple(x + int(i == 2 * a + b) for i, x in enumerate(hist))

    def follow(p, hist):
        _, a, k = solve(hist)
        if a < 0:
            x, y = errors(p, k)
            return np.array([x, y, sum(p) * sum(hist[:2]), sum(p) * sum(hist[2:])])
        return sum(
            follow(advance(p, world, a, b), increment(hist, a, b)) for b in (0, 1)
        )

    x, y, z, w = follow(root(world), (0, 0, 0, 0))
    solve.cache_clear()
    return [(x + y) * 0.5 + (z + 2 * w) / 64, x, y, z, w]


def mixed(world):
    prior = root(world)

    def follow(p, u):
        a = t.plan(u, 6 - len(p[1]))[1]
        if a < 0:
            x, y = errors(p[0], t.choose(u))
            return np.array(
                [x, y, sum(p[0]) * p[1].count(0), sum(p[0]) * p[1].count(1)]
            )
        return sum(
            follow((advance(p[0], world, a, b), p[1] + (a,)), t.step(u, a, b))
            for b in (0, 1)
        )

    x, y, z, w = follow((prior, ()), t.start(2))
    return [(x + y) * 0.5 + (z + 2 * w) / 64, x, y, z, w]


def trial(seed):
    rng = Random(seed)
    out = []
    for law in LAWS:
        x = reports(rng, law, 256)
        arms = [evaluate(law, prop) for prop in (law, *LAWS[:2])] + [mixed(law)]
        sites = []
        for n in (4, 32, 256):
            params = fit(x[:n])
            site = evaluate(law, params)
            sites.append({"n": n, "params": params, "paid": 6 * n / 64, "stats": site})
            assert site[0] >= arms[0][0] - 1.0e-10
        out.append({"law": law, "arms": arms, "sites": sites})
    return {"seed": seed, "rows": out}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
