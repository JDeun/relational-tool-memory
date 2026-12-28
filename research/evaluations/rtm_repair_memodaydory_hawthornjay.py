"""Minimum independent rechecks until some common Bayes decision exists."""

import json
import math
from functools import cache

import numpy as np
import rtm_repair_memodaydory_cedarplover as d

f = d.f
SEEDS = range(61001001, 61001009)


@cache
def scale(n):
    _, w = f.atoms(n)
    u = w.sum(1)
    v = u**2 - (w * w).sum(1)
    den = math.lcm(*map(int, np.r_[u, v]))
    return [[den // int(i) for i in z] for z in (u, v)]


def mass(fields):
    w, sig, goal, _ = f.codes(fields)
    one, two = f.fold(w, sig, goal)
    # The mean over three mixture rates gives equal weights to one and two terms.
    p, q = scale(fields[0])
    return sum(
        int(a) * x.astype(object) + int(b) * y.astype(object)
        for a, b, x, y in zip(p, q, one, two, strict=True)
    )


def allowed(z):
    s = z @ d.BITS
    score = s - (z.sum(1, keepdims=True) - s)
    single = ((2 * d.BITS[None] - 1) * score[:, None] >= 0).all(2)
    pair = z == z.max(1, keepdims=True)
    return (single[:, :, None] & pair[:, None]).reshape(9, 16)


SUB = (np.arange(256)[:, None] >> (np.arange(8))) & 1


def minimum(ok):
    bad = ~ok
    fast = int(bad[1:, ok[0]].sum(0).min())
    feasible = ((1 - SUB) @ bad[1:] == 0) & ok[0]
    brute = int(SUB.sum(1)[feasible.any(1)].min())
    assert fast == brute
    return fast


def trial(rng, e):
    clean, _ = f.packet(rng, e[:3])
    loc = int(rng.integers(1, 9)) if rng.random() < e[3] else 0
    z = mass(f.edit(clean, loc))
    ok = allowed(z)
    for t in range(9):
        assert ok[t].any()
    return minimum(ok)


def study(seeds=SEEDS):
    def counts(rng):
        return [
            np.bincount([trial(rng, e) for _ in range(32)], minlength=9).tolist()
            for e in d.TEST
        ]

    return [counts(np.random.default_rng(t)) for t in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
