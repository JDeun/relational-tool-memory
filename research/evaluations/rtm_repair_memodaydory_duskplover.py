"""Three binary challenges, latent switching regime and unknown transmission."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import isqrt, prod

SIG = (-1, 1)
CELLS = tuple(product(SIG, repeat=4))
RATES = (Q(1, 4), Q(2, 5), Q(3, 5), Q(4, 5))
GRID = tuple(Q(i, 4) for i in range(5))


def mass(v, x):
    return (1 + v * x) / 2


def distribution(a, b, w, d, g, fresh):
    out = []
    for z, *row in CELLS:
        s = Q(0)
        for f in SIG:

            def point(x, row=row):
                return prod(mass(t, x) for t in row)

            like = (
                point(w * d * f + (1 - w) * g)
                if fresh
                else w * point(d * f) + (1 - w) * point(g)
            )
            s += mass(f, a) * mass(z, b * f) * like
        out.append(s)
    return out


def moments(p):
    return [
        [
            sum(
                v * prod(key[1 : j + 1]) * key[0] ** k
                for key, v in zip(CELLS, p, strict=True)
            )
            for k in (0, 1)
        ]
        for j in range(4)
    ]


def inverse(m):
    return [
        sum(
            (m[sum(sel)][0] + z * m[sum(sel)][1])
            * prod(t**i for t, i in zip(row, sel, strict=True))
            for sel in product(range(2), repeat=3)
        )
        / 16
        for z, *row in CELLS
    ]


def root(x):
    q = Q(isqrt(x.numerator), isqrt(x.denominator))
    assert q * q == x
    return q


def solve(m):
    (_, mu), (x, y), (v, p), (t, u) = m
    c = y - x * mu
    if c == 0:
        return "hold", None
    if p > v * mu:
        e = (p - v * mu) / (2 * c)
        a = (x - e) / root(v - 2 * e * x + e * e)
        return "fresh", (a, mu / a)
    h2 = (u - t * mu) / c
    h = root(h2)
    if v == h2:
        if x * y == mu * v:
            return "either", (x / h, y / h)
        b = (y - h * mu) / (h - x)
        return "fixed", (mu / b, b)
    g = (t - h2 * x) / (v - h2)
    w = (v - g * g) / (h2 - g * g)
    a = (x - (1 - w) * g) / (w * h)
    return "fixed", (a, mu / a)


def study():
    count = Counter()
    for a, b in product(RATES, repeat=2):
        for w, d, g in product(GRID, repeat=3):
            for fresh in (False, True):
                p = distribution(a, b, w, d, g, fresh)
                m = moments(p)
                assert sum(p) == 1 and p == inverse(m)
                mode, answer = solve(m)
                expected = (
                    "hold"
                    if w * d == 0
                    else "either"
                    if w == 1 or (fresh and g == 0)
                    else "fresh"
                    if fresh
                    else "fixed"
                )
                assert mode == expected
                assert answer == ((a, b) if w * d else None)
                count[mode] += 1
    return count


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
