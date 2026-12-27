"""Finite-horizon marginal and joint diagnostics with hidden exceptions."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, combinations_with_replacement, permutations, product
from math import prod

TOOLS = range(4)
WORLDS = sorted(set(permutations((1, 1, -1, 0))))
PAIRS = tuple(combinations(TOOLS, 2))
SIGNS = tuple(product((1, -1), repeat=2))
START = ((0, 0),) * 4


def update(s, k, z):
    a, b = s[k]
    return s[:k] + ((a + int(z == 1), b + int(z == -1)),) + s[k + 1 :]


@cache
def weights(s):
    return tuple(
        prod((2 + v) ** a * (2 - v) ** b for (a, b), v in zip(s, world, strict=True))
        for world in WORLDS
    )


def signs(s, i, j, mode):
    if mode == "pool":
        return 1, 1
    if mode == "separate":
        return tuple(1 if 2 * 3 ** s[k][0] >= 3 ** s[k][1] else -1 for k in (i, j))
    w = weights(s)
    a = sum(v * t[i] for v, t in zip(w, WORLDS, strict=True))
    b = sum(v * t[j] for v, t in zip(w, WORLDS, strict=True))
    if mode == "single":
        return (1 if a >= 0 else -1, 1 if b >= 0 else -1)
    c = sum(v * t[i] * t[j] for v, t in zip(w, WORLDS, strict=True))
    return max(
        SIGNS,
        key=lambda y: (2 * (a * y[0] + b * y[1]) + c * prod(y), a * y[0] + b * y[1]),
    )


@cache
def terminal(s, mode):
    w = weights(s)
    x = y = 0
    for i, j in PAIRS:
        a, b = signs(s, i, j, mode)
        for t, v in zip(WORLDS, w, strict=True):
            p = 2 + a * t[i]
            q = 2 + b * t[j]
            x += 2 * (p + q) * v
            y += p * q * v
    return x, y


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


@cache
def best(s, n, mode):
    if n == 0:
        return terminal(s, mode), None
    arms = [
        add(*(best(update(s, k, z), n - 1, mode)[0] for z in (1, -1))) for k in TOOLS
    ]
    index = max(TOOLS, key=lambda k: arms[k][mode == "pair"])
    return arms[index], index


@cache
def assess(s, n, policy, read):
    if not n:
        return terminal(s, read)
    if isinstance(policy, tuple):
        idx, sub = policy[0], policy[1:]
    else:
        idx, sub = best(s, n if policy != "greedy" else 1, "single")[1], policy
    return add(*(assess(update(s, idx, z), n - 1, sub, read) for z in (1, -1)))


def fraction(v, n):
    return [str(Q(x, 96 * len(WORLDS) * 4**n)) for x in v]


def row(n):
    order = max(
        combinations_with_replacement(TOOLS, n),
        key=lambda ks: assess(START, n, ks, "single")[0],
    )
    plan = best(START, n, "single")[0]
    fixed = assess(START, n, order, "single")
    one = assess(START, n, "greedy", "single")
    sep = assess(START, n, "plan", "separate")
    pooled = assess(START, n, "plan", "pool")
    assert plan[0] >= max(one[0], fixed[0], sep[0], pooled[0])
    return dict(
        n=n,
        order=order,
        **{
            key: fraction(v, n)
            for key, v in zip(
                ("plan", "fixed", "greedy", "separate", "pooled"),
                (plan, fixed, one, sep, pooled),
                strict=True,
            )
        },
    )


if __name__ == "__main__":
    print(json.dumps([row(n) for n in range(8)], sort_keys=True))
