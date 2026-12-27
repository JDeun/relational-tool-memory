"""Exact adaptive probe plans under an uncertain transfer model."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import prod

import rtm_repair_memodaydory_purplefinch as p

KEYS = "PNIO"
K = range(4)
MIX = (1, 1, 1, 1)
PRIORS = {k: tuple(int(i == j) for i in K) for j, k in enumerate(KEYS)} | {"mix": MIX}
WORLDS = tuple(product((1, -1, 0), repeat=4))


def probability(world):
    return (
        64 * int(world in p.WORLDS),
        64 * int(tuple(-z for z in world) in p.WORLDS),
        3 * 2 ** world.count(1),
        768 * int(not any(world)),
    )


def moments(rows):
    return (
        sum(v for v, _ in rows),
        tuple(sum(v * w[i] for v, w in rows) for i in K),
        tuple(sum(v * w[i] * w[j] for v, w in rows) for i, j in p.PAIRS),
    )


def brute(s):
    rows = [[] for _ in K]
    for world in WORLDS:
        like = prod(
            (2 + v) ** a * (2 - v) ** b for (a, b), v in zip(s, world, strict=True)
        )
        for j, weight in enumerate(probability(world)):
            if weight:
                rows[j].append((weight * like, world))
    return tuple(map(moments, rows))


@cache
def factors(s):
    pos = moments([(v * 64, w) for v, w in zip(p.weights(s), p.WORLDS, strict=True)])
    rev = tuple((b, a) for a, b in s)
    neg = moments(
        [
            (v * 64, tuple(-x for x in w))
            for v, w in zip(p.weights(rev), p.WORLDS, strict=True)
        ]
    )
    sums = [2 * 3**a + 3**b + 2 ** (a + b) for a, b in s]
    d = [2 * 3**a - 3**b for a, b in s]
    z = 3 * prod(sums)
    iid = (
        z,
        tuple(z // sums[i] * d[i] for i in K),
        tuple(z // (sums[i] * sums[j]) * d[i] * d[j] for i, j in p.PAIRS),
    )
    null = (768 * 2 ** sum(map(sum, s)), (0,) * 4, (0,) * 6)
    return pos, neg, iid, null


def combine(s, prior):
    stats = factors(s)
    return sum(a[0] * w for a, w in zip(stats, prior, strict=True)), tuple(
        sum(a[1][i] * w for a, w in zip(stats, prior, strict=True)) for i in K
    )


def actions(s, prior):
    return tuple(1 if x >= 0 else -1 for x in combine(s, prior)[1])


@cache
def utilities(s, y):
    out = []
    for z, a, c in factors(s):
        d = sum(a[i] * y[i] for i in K)
        both = (
            24 * z
            + 6 * d
            + sum(t * y[i] * y[j] for t, (i, j) in zip(c, p.PAIRS, strict=True))
        )
        out.extend((48 * z + 6 * d, both))
    return tuple(out)


def utility(values, prior):
    return sum(v * w for v, w in zip(values[::2], prior, strict=True))


@cache
def plan(s, n, prior):
    if n == 0:
        return utilities(s, actions(s, prior)), None
    options = []
    for k in K:
        a, b = [plan(p.update(s, k, z), n - 1, prior)[0] for z in (1, -1)]
        options.append(tuple(x + y for x, y in zip(a, b, strict=True)))
    i = max(K, key=lambda j: utility(options[j], prior))
    return options[i], i


def risk(prior, n):
    v = plan(p.START, n, prior)[0]
    return tuple(Q(a, 768 * 96 * 4**n) for a in v)


def check():
    frontier = {p.START}
    size = 0
    for _ in range(4):
        for s in frontier:
            assert factors(s) == brute(s)
            size += 1
        frontier = {p.update(s, k, z) for s in frontier for k in K for z in (-1, 1)}
    return size


def study():
    data = {}
    for n in range(8):
        metrics = {name: risk(prior, n) for name, prior in PRIORS.items()}
        metrics["pool"] = risk(PRIORS["O"], 0)
        assert all(
            metrics[k][2 * i] >= v[2 * i]
            for i, k in enumerate(KEYS)
            for v in metrics.values()
        )
        assert all(sum(metrics["mix"][::2]) >= sum(v[::2]) for v in metrics.values())
        data[n] = {k: list(map(str, v)) for k, v in metrics.items()}
    return {"checks": check(), "rows": data}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
