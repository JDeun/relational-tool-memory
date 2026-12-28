"""Exact propagation of mechanism-labelled parity products versus full state mass."""

import json
from fractions import Fraction as Q

K = range(3)
A = range(16)
PI = (Q(1, 2), Q(1, 3), Q(1, 6))


def parity(a, s):
    return (-1) ** ((a & s).bit_count())


def transform(x):
    return [[sum(p * parity(a, s) for s, p in enumerate(row)) for a in A] for row in x]


def normalize(x):
    d = sum(map(sum, x))
    return [[p / d for p in row] for row in x]


def update(w, i, y, strength, r, g, ell):
    mask = 1 << i
    d = 1 + y * sum(strength[k] * w[k][mask] for k in K)
    a0 = [[(w[k][a] + y * strength[k] * w[k][a ^ mask]) / d for a in A] for k in K]
    out = [[Q(0)] * 16 for k in K]
    for a in A:
        f = (1 - 2 * g) ** (a.bit_count() % 2)
        for j, p in enumerate(ell):
            if a >> j & 1:
                f *= 1 - 2 * p
        total = sum(row[a] for row in a0)
        for k in K:
            out[k][a] = f * ((1 - r) * a0[k][a] + r * PI[k] * total)
    return out


def direct(prob, i, y, strength, r, g, ell):
    z = normalize(
        [[prob[k][s] * (1 + y * strength[k] * parity(1 << i, s)) for s in A] for k in K]
    )
    for mask, p in [(15, g)] + [(1 << j, v) for j, v in enumerate(ell)]:
        z = [[(1 - p) * row[s] + p * row[s ^ mask] for s in A] for row in z]
    return [
        [(1 - r) * z[k][s] + r * PI[k] * sum(row[s] for row in z) for s in A] for k in K
    ]


def audit(j):
    q = normalize(
        [[Q(1 + ((k + 2) * (s + 1) ** 2 + (j + 1) * s) % 29) for s in A] for k in K]
    )
    w = transform(q)
    for t in range(8):
        law = [Q(2, 3) if t % 3 == 0 else Q(3, 5) * int(k + 1 == t % 3) for k in K]
        args = (
            (t + j) % 4,
            (-1) ** (t // 2 + j),
            law,
            (0, Q(1, 8), Q(1, 2), 1)[j],
            Q(j, 16),
            [Q((i + t) % 4, 20) for i in range(4)],
        )
        w = update(w, *args)
        q = direct(q, *args)
        assert transform(q) == w
        assert [[v / 16 for v in row] for row in transform(w)] == q
    return [sum(row) for row in q]


def study():
    return {"checks": 32, "masses": [audit(j) for j in range(4)]}


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
