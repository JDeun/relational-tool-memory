"""Identify the paired rate law without giving the observer rate labels."""

import json
from fractions import Fraction as Q
from itertools import combinations
from math import prod

import rtm_repair_memodaydory_shriketit as s
from rtm_repair_memodaydory_shriketit import K


def transpose(a):
    return list(zip(*a, strict=True))


def mult(a, b):
    return [
        tuple(sum(u * v for u, v in zip(row, col, strict=True)) for col in transpose(b))
        for row in a
    ]


def inverse(a):
    rows, piv = s.reduce_rows(
        [list(row) + [int(i == j) for j in K] for i, row in enumerate(a)]
    )
    assert piv == list(K)
    return [tuple(r[4:]) for r in rows]


def g(log):
    x = [t[0][0] for t in log]
    return (Q(1),) + tuple(
        Q(16 * sum(a * b for a, b in zip(x[:-d], x[d:], strict=True)), 4 - d)
        for d in (1, 2, 3)
    )


def study():
    data = s.obs()
    z = sum(t[1][0] for t in data)
    rho = tuple(1 - Q(v, 4) for v in s.r.f.RATES)
    moments = [[Q(0) for _ in K] for _ in K]
    for log, row in data:
        for i, v in enumerate(g(log)):
            for j, t in enumerate(row):
                moments[i][j] += v * t / z
    assert moments == [[r**i for r in rho] for i in K]
    inv = inverse(moments)
    det = prod(rho[j] - rho[i] for i, j in combinations(K, 2))
    law = [(4, 1, 2, 0), (0, 2, 5, 3), (1, 1, 1, 1), (2, 0, 3, 1)]
    law = [tuple(Q(v, 27) for v in row) for row in law]
    assert sum(map(sum, law)) == 1
    joint = mult(mult(moments, law), transpose(moments))
    recovered = mult(mult(inv, joint), transpose(inv))
    assert recovered == law
    muted = [(a, d, c, b) for a, b, c, d in law]
    V = list(s.merge(data, s.verified).values())

    def observable(q):
        return mult(mult(V, q), transpose(V))

    assert law != muted and observable(law) == observable(muted)
    assert mult(mult(moments, muted), transpose(moments)) != joint
    return {
        "det": det,
        "moments": moments,
        "inverse": inv,
        "recovered": recovered,
        "alternative": muted,
        "max_inverse": max(abs(x) for row in inv for x in row),
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
