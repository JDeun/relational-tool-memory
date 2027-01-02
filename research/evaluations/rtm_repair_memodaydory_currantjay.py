"""Matched reference probes under latent sign drift."""

import json
from fractions import Fraction as Q
from itertools import product

S = (-1, 1)


def like(a, b, e):
    return 1 - e if a == b else e


def terminal(h, e, slots):
    risk = Q(0)
    for reads in product(S, repeat=3):
        a = {s: Q(0) for s in S}
        for path in product(S, repeat=3):
            p = like(path[0], path[1], h) * like(path[1], path[2], h) / 2
            for i, y in zip(slots, reads, strict=True):
                p *= like(path[i], y, e)
            a[path[-1]] += p
        risk += min(a.values())
    return risk


def two(h, e):
    fixed = adaptive = Q(0)
    for u, v in product(S, repeat=2):
        prior = {
            (a, b): like(a, 1, h) * like(b, 1, h) * like(a, u, e) * like(b, v, e)
            for a, b in product(S, repeat=2)
        }
        cost = []
        for i in range(2):
            r = Q(0)
            for y, j in product(S, range(2)):
                r += min(
                    sum(w * like(s[i], y, e) for s, w in prior.items() if s[j] == t)
                    for t in S
                )
            cost.append(r)
        fixed += cost[0]
        adaptive += min(cost)
    return fixed, adaptive


def solve(h, e):
    start = terminal(h, e, [0] * 3)
    flip = 2 * h * (1 - h)
    assert start == flip + (1 - 2 * flip) * (3 * e**2 - 2 * e**3)
    every = terminal(h, e, range(3))
    a, b = two(h, e)
    assert b <= a
    for truth, pol, read in product(S, repeat=3):
        assert like(read, truth * pol, e) == like(read, (-truth) * (-pol), e)
    return h, e, start, every, a, b


def study():
    return [
        solve(*pair)
        for pair in product(
            (Q(0), Q(1, 20), Q(1, 5), Q(1, 2)), (Q(0), Q(1, 10), Q(1, 4))
        )
    ]


if __name__ == "__main__":
    print(json.dumps(study(), default=str))
