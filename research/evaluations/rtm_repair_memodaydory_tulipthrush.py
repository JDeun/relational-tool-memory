"""Parity witnesses with the same low-order moments and opposite future answers."""

import json
from fractions import Fraction as Q
from itertools import product

S = (-1, 1)


def moments(t, f, g, a, b):
    rows = []
    for u, v, w, z in product(S, repeat=4):
        p = (1 + t * u * v * w) / 16
        rows.append((p, (u, v, w, z)))
    for i in range(4):
        for j in range(i + 1, 5):
            assert sum(p * x[i] * (x[j] if j < 4 else 1) for p, x in rows) == 0
    first = [(p * (1 + f * a * x[0]), x) for p, x in rows]
    final = [(p * (1 + g * b * x[1]), x) for p, x in first]
    assert sum(v[0] for v in final) == 1
    pair = sum(p * x[1] * x[2] for p, x in first)
    pred = sum(p * x[2] for p, x in final)
    assert pair == t * f * a and pred == t * f * g * a * b
    return pred


def study():
    tests = []
    for t, f, g, a, b in product(
        (Q(1, 4), Q(1, 2), Q(1)),
        (Q(1, 2), Q(3, 4), Q(1)),
        (Q(1, 2), Q(3, 4), Q(1)),
        S,
        S,
    ):
        values = [moments(d * t, f, g, a, b) for d in S]
        assert values[0] == -values[1] != 0
        tests.append([t, f, g, a, b, *values])
    for u, v in product(S, repeat=2):
        for x, y in product(S, repeat=2):
            assert int(u == x and v == y) * 4 == 1 + u * x + v * y + u * v * x * y
    return {"two": 16, "checks": tests}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
