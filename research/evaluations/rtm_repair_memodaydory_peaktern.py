"""Prioritize one type of first reading when paired follow-ups have a fixed budget."""

import json
from functools import cache
from itertools import product
from math import comb, prod

import rtm_repair_memodaydory_cranewren as c

LAW = tuple(map(c.observed, c.P))
P = c.marg(LAW[0])[0]
B = tuple((v[1] / (1 - P), v[3] / P) for v in LAW)


def channel():
    (a, b), (d, e) = B
    slope = (a - d) / (b - e)
    s = a - slope * b
    t = s + slope
    assert 0 <= s <= 1 and 0 <= t <= 1
    assert all((1 - v) * s + v * t == u for u, v in B)
    return s, t


def mass(p, n, i):
    return comb(n, i) * p**i * (1 - p) ** (n - i)


@cache
def hit(k, m):
    def table(u, v):
        return [
            mass(u, k - m, i) * mass(v, m, j)
            for i in range(k - m + 1)
            for j in range(m + 1)
        ]

    return c.utility([table(*r) for r in B])


def avg(n, k):
    positive = sum(mass(P, n, i) * hit(k, min(i, k)) for i in range(n + 1))
    negative = sum(mass(P, n, i) * hit(k, max(0, k + i - n)) for i in range(n + 1))
    blind = sum(mass(P, k, i) * hit(k, i) for i in range(k + 1))
    assert positive >= blind >= negative
    return positive, blind, negative


def brute(x, k):
    total = 0
    for y in product((0, 1), repeat=k):
        total += (
            max(
                prod(r[i] if j else 1 - r[i] for i, j in zip(x[:k], y, strict=True))
                for r in B
            )
            / 2
        )
    return total


def study():
    for x in product((0, 1), repeat=4):
        for k in range(5):
            assert hit(k, sum(x[:k])) == brute(x, k)
    return {
        "channel": list(map(str, channel())),
        "accuracy": {
            str(n): [list(map(str, avg(n, k))) for k in range(n + 1)]
            for n in (1, 4, 8, 16)
        },
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
