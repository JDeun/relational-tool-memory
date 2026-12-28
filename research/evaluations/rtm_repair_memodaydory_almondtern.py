"""Exact tensor product for two revisable ternary records."""

import json
from fractions import Fraction as Q
from itertools import product

KEYS = (-1, 0, 1, None)


def weight(y):
    if y is None:
        return (1, 0, 0)
    return (0, Q(y, 2), Q(1, 2)) if y else (1, 0, -1)


def normalize(v):
    return tuple(x / v[0] for x in v) if v[0] else None


def inner(a, b):
    return tuple(
        sum(x * y for x, y in zip(a, col, strict=True)) for col in zip(*b, strict=True)
    )


def source(n):
    events = []
    for x, y, z, h in product((-1, 1), KEYS[:3], KEYS[:3], (-1, 1)):
        mass = (
            (7 + n + h * x)
            * (5 + y * h + 2 * x * z + h * z * y)
            * (4 + (1 - y * y) * (1 - z * z) * (n + 1))
        )
        feat = [1] + [
            x ** (j % 2) * h ** (j % 3) * (1 if ((j + n) * x + h + j) % 5 < 3 else -1)
            for j in range(12)
        ]
        events.append((y, z, mass, feat))
    total = sum(t[2] for t in events)
    return [(y, z, Q(w, total), v) for y, z, w, v in events]


def trial(n):
    rows = source(n)

    def calc(fn):
        return inner([w * fn(y, z) for y, z, w, v in rows], [v for y, z, w, v in rows])

    raw = [
        [calc(lambda y, z, i=i, j=j: y**i * z**j) for j in range(3)] for i in range(3)
    ]
    assert raw[0][0][0] == 1
    saved = [v for block in raw for row in block for v in row][1:]
    assert len(saved) == 116
    vals = [1, *saved]
    data = [
        [vals[39 * i + 13 * j : 39 * i + 13 * j + 13] for j in range(3)]
        for i in range(3)
    ]
    done = 0
    for b in KEYS:
        collapsed = [inner(weight(b), row) for row in data]
        p = collapsed[0][0]
        small = [v / p for row in collapsed for v in row][1:]
        assert len(small) == 38
        full = [1, *small]
        work = [full[j : j + 13] for j in (0, 13, 26)]
        for a in KEYS:
            truth = calc(
                lambda y, z, a=a, b=b: (a is None or a == y) and (b is None or b == z)
            )
            obs = inner(weight(a), work)
            assert inner(weight(a), collapsed) == truth
            assert normalize(obs) == normalize(truth) and obs[0] * p == truth[0]
            done += 1
    return [len(saved), len(small), done]


def study():
    return [trial(i) for i in range(5)]


if __name__ == "__main__":
    print(json.dumps(study()))
