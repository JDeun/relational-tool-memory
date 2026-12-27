"""Optimal clarification when the syntax class and replies are uncertain."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import combinations_with_replacement, product
from math import comb, prod

import rtm_repair_memodaydory_fieldlark as f

IDS = tuple(range(4))
ZERO = (0,) * 4
GROUPS = [f.families(k)[ZERO] for k in (1, 2, 3)]
TABLES = tuple(product((0, 1), repeat=4))
PR = {
    k: tuple(16 // len(g) if r in g else 0 for r in TABLES)
    for k, g in enumerate(GROUPS, 1)
}
PR[0] = tuple(sum(z) for z in zip(*PR.values(), strict=True))


def move(s, i, b):
    return tuple(a + (1 if b else -1) * (j == i) for j, a in enumerate(s))


@cache
def raw(s, kind=0):
    return tuple(
        w * 7 ** sum(max(0, a * (2 * b - 1)) for a, b in zip(s, row, strict=True))
        for row, w in zip(TABLES, PR[kind], strict=True)
    )


def factor(s, i, b):
    return 7 if s[i] * (2 * b - 1) < 0 else 1


@cache
def stop(s, kind):
    weights = raw(s, kind)
    z = sum(weights)
    leaks = [sum(v for v, r in zip(weights, TABLES, strict=True) if r[i]) for i in IDS]
    acts = tuple(int(2 * v > z) if 4 * min(v, z - v) < z else None for v in leaks)
    risk = sum(min(4 * v, 4 * (z - v), z) for v in leaks)
    return risk * 4, acts


@cache
def plan(s, n, kind, ask):
    z = sum(raw(s, kind))
    options = [(stop(s, kind)[0] * 8**n, -1)]
    if n:
        for i in IDS:
            risk = sum(
                factor(s, i, b) * plan(move(s, i, b), n - 1, kind, ask)[0]
                for b in f.BITS
            )
            options.append((risk + ask * z * 8**n, i))
    return min(options)


def solve(n, kind=0, ask=0):
    v, k = plan(ZERO, n, kind, ask)
    return Q(v, sum(PR[kind]) * 64 * 8**n), k


def fixed(q):
    ns = [q.count(i) for i in IDS]
    total = 0
    for hits in product(*(range(n + 1) for n in ns)):
        s = tuple(2 * a - n for n, a in zip(ns, hits, strict=True))
        mult = prod(
            comb(n, a) * 7 ** min(a, n - a) for n, a in zip(ns, hits, strict=True)
        )
        brute = tuple(
            w * 7 ** sum(a if b else n - a for a, n, b in zip(hits, ns, r, strict=True))
            for w, r in zip(PR[0], TABLES, strict=True)
        )
        assert brute == tuple(
            w * 7 ** sum(min(a, n - a) for n, a in zip(ns, hits, strict=True))
            for w in raw(s)
        )
        total += mult * stop(s, 0)[0]
    return Q(total, sum(PR[0]) * 64 * 8 ** len(q))


@cache
def lengths(s, n):
    k = plan(s, n, 0, 1)[1]
    if k < 0:
        return (sum(raw(s)) * 8**n,) + (0,) * n
    paths = [
        tuple(factor(s, k, b) * v for v in lengths(move(s, k, b), n - 1))
        for b in f.BITS
    ]
    return (0,) + tuple(map(sum, zip(*paths, strict=True)))


def trial(n):
    best, q = min((fixed(q), q) for q in combinations_with_replacement(IDS, n))
    adaptive = solve(n)[0]
    assert adaptive <= best
    p = lengths(ZERO, n)
    assert sum(p) == sum(PR[0]) * 8**n
    return {
        "n": n,
        "fixed": best,
        "q": q,
        "adaptive": adaptive,
        "paid": solve(n, 0, 1)[0],
        "lengths": p,
        "checks": Q(sum(i * v for i, v in enumerate(p)), sum(p)),
    }


if __name__ == "__main__":
    print(json.dumps([trial(i) for i in range(7)], default=str, sort_keys=True))
