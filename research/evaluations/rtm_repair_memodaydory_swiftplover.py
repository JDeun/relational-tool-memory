"""Exact attainable gains from one historical pair under a single new reading."""

import json
from fractions import Fraction as Q
from itertools import product

SIG = (-1, 1)
PAIRS = tuple(product(SIG, repeat=2))


def mass(x, p):
    return p if x == 1 else 1 - p


def joint(r, s):
    return [(1 + x * y * r * s) / 4 for x, y in PAIRS]


def optimal(row):
    return [
        max(sum(m for m, xy in zip(row, PAIRS, strict=True) if xy[i] == v) for v in SIG)
        for i in range(2)
    ] + [max(row)]


def score(r, e, p, q, kind):
    out = [Q(0)] * 3
    absolute = Q(0)
    for w in SIG:
        a = [
            mass(s, q)
            * {"pair": (1 + r * s * w) / 2, "separate": Q(1, 2), "known": Q(s == w)}[
                kind
            ]
            for s in SIG
        ]
        absolute += r * abs(a[1] - a[0])
        prior = [
            sum(u * v for u, v in zip(a, b, strict=True))
            for b in zip(*(joint(r, s) for s in SIG), strict=True)
        ]
        for i, action in enumerate((p, 1 - p)):
            for obs in SIG:
                row = [
                    v * action * mass(xy[i] * obs, 1 - e)
                    for v, xy in zip(prior, PAIRS, strict=True)
                ]
                out = [x + y for x, y in zip(out, optimal(row), strict=True)]
    c = 1 - 2 * e
    assert out == [
        (2 + 2 * c * (p + (1 - p) * absolute)) / 4,
        (2 + 2 * c * (1 - p + p * absolute)) / 4,
        (1 + c) * (1 + absolute) / 4,
    ]
    return out


def solve(r, e, p, q):
    base, learn, known = [score(r, e, p, q, k) for k in ("separate", "pair", "known")]
    assert all(u <= v <= z for u, v, z in zip(base, learn, known, strict=True))
    assert all(u < v for u, v in zip(base, learn, strict=True)) == (
        0 < p < 1 and e < Q(1, 2) and abs(2 * q - 1) < r
    )
    return [r, e, p, q, base, learn, known]


def study():
    return [
        solve(*params)
        for params in product(
            (Q(1, 5), Q(3, 5), Q(1)),
            (Q(0), Q(1, 10), Q(1, 2)),
            (Q(0), Q(1, 2), Q(1)),
            (Q(1, 5), Q(1, 2), Q(4, 5)),
        )
    ]


if __name__ == "__main__":
    print(json.dumps(study(), default=str))
