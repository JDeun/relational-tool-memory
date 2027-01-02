"""Identifiability of a noisy signed population from repeated physical reads."""

import json
from fractions import Fraction as Q
from itertools import product
from math import prod

SIGNS = (1, -1, 0)
GRID = [
    (p, q, 8 - p - q, k) for p in range(9) for q in range(9 - p) for k in range(1, 5)
]


def distribution(param, n):
    p, q, r, k = param
    return {
        seq: sum(
            Q(c, 8) * prod(Q(4 + z * s * k, 8) for z in seq)
            for c, s in zip((p, q, r), SIGNS, strict=True)
        )
        for seq in product((1, -1), repeat=n)
    }


def moments(param, n):
    law = distribution(param, n)
    assert sum(law.values()) == 1
    m = tuple(
        sum(prob * prod(row[:i]) for row, prob in law.items()) for i in range(1, n + 1)
    )
    p, q, _r, k = param
    assert all(v == Q(k, 4) ** j * Q(p + (-1) ** j * q, 8) for j, v in enumerate(m, 1))
    return m, tuple(law.values())


def run(n):
    known = set()
    unknown = {}
    full = {}
    for par in GRID:
        m, law = moments(par, n)
        p, q, _r, k = par
        known.add((k, m))
        unknown.setdefault(m, []).append(par)
        assert full.setdefault(m, law) == law
        if n >= 2:
            a = Q(k, 4)
            assert (m[1] / a**2 + m[0] / a) / 2 == Q(p, 8)
            assert (m[1] / a**2 - m[0] / a) / 2 == Q(q, 8)
        if n == 4 and m[1]:
            assert m[3] / m[1] == Q(k, 4) ** 2
    return {
        "n": n,
        "known": len(known),
        "unknown": len(unknown),
        "distinct": len(set(full.values())),
        "ambiguous": sum(len(v) > 1 for v in unknown.values()),
        "nontrivial": [v for v in unknown.values() if len(v) > 1 and v[0][0] + v[0][1]][
            :2
        ],
    }


def study():
    symmetric = (1, 1, 6, 4), (4, 4, 0, 2)
    assert all(moments(symmetric[0], n) == moments(symmetric[1], n) for n in (1, 2, 3))
    a, b = [moments(k, 4)[0] for k in symmetric]
    return {
        "rows": list(map(run, range(1, 5))),
        "params": len(GRID),
        "joint": list(map(str, a)),
        "other": list(map(str, b)),
        "independent": str(a[0] ** 2),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
