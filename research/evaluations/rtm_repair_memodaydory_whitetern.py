"""Exact small-system arithmetic of a terminal query, excluding common work."""

import json
from fractions import Fraction as Q
from random import Random


def trial(d, f, m, g):
    counts = [0, 0]

    def times(a, b):
        counts[phase] += 1
        return a * b

    def vector(n):
        return [Q(g.randrange(-8, 9), 9) for _ in range(n)]

    x = [vector(f) for _ in range(d)]
    q = vector(d)
    decay = Q(5, 8)
    rows = [(vector(d), vector(f), Q(g.randrange(1, 6), 6)) for _ in range(m)]

    def project(a, t):
        return [
            sum(times(u, b) for u, b in zip(a, col, strict=True))
            for col in zip(*t, strict=True)
        ]

    phase = 0
    z = [[times(u, decay) for u in row] for row in x]
    for k, v, beta in rows:
        h = project(k, z)
        diff = [times(beta, a - b) for a, b in zip(v, h, strict=True)]
        z = [
            [cell + times(key, y) for cell, y in zip(row, diff, strict=True)]
            for row, key in zip(z, k, strict=True)
        ]
    a = project(q, z)
    phase = 1
    s = [0] * f
    for k, v, beta in reversed(rows):
        c = times(beta, sum(times(i, j) for i, j in zip(k, q, strict=True)))
        s = [p + times(c, y) for p, y in zip(s, v, strict=True)]
        q = [u - times(c, y) for u, y in zip(q, k, strict=True)]
    b = [p + times(y, decay) for p, y in zip(s, project(q, x), strict=True)]
    assert a == b
    assert counts == [2 * d * f + m * (2 * d * f + f), d * f + f + m * (2 * d + 1 + f)]
    return counts


def study():
    cases = []
    for seed in range(39201001, 39201005):
        g = Random(seed)
        for d in range(1, 9):
            for f in range(1, 9):
                for m in range(1, 7):
                    a, b = trial(d, f, m, g)
                    cases.append((a, b))
    a, b = trial(3, 2, 3, Random(39201999))
    return {
        "n": len(cases),
        "reduce": sum(i > j for i, j in cases),
        "tie": sum(i == j for i, j in cases),
        "increase": sum(i < j for i, j in cases),
        "costs": [[n, 4 * n * a, 4 * n * b, 8 * b] for n in (1, 2, 4, 8)],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
