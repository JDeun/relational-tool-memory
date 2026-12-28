"""A useful one-bit relation still admits an exact direct realization."""

import json
from fractions import Fraction as Q
from itertools import product

S = (-1, 1)


def ordered(pair, z):
    return pair if z == 1 else pair[::-1]


def read(state, y, z):
    return ordered((y, state * y), z)


def trial(e):
    out = {k: [Q(0)] * 3 for k in ("without", "inside", "direct")}
    checks = 0
    for r, s, z, b in product(S, repeat=4):
        w = (e if b == -1 else 1 - e) / 8
        y = s * b
        actual = ordered((s, r * s), z)
        inside = r
        pred = {
            "without": ordered((y, 1), z),
            "inside": read(inside, y, z),
            "direct": ordered((y, r * y), z),
        }
        for k, v in pred.items():
            for i in range(2):
                out[k][i] += w * (v[i] == actual[i])
            out[k][2] += w * (v == actual)
        for revision in (-r, r, -r):
            old = read(inside, y, z)
            inside = -inside
            new = read(inside, y, z)
            assert inside == revision and new == ordered((y, revision * y), z)
            assert sum(x != v for x, v in zip(old, new, strict=True)) == 1
            checks += 1
    assert out["direct"] == out["inside"] == [1 - e] * 3
    assert out["without"] == [(1 - e + Q(1, 2)) / 2] * 2 + [(1 - e) / 2]
    return {"error": e, "hit": out, "checks": checks}


def study():
    return [trial(q) for q in (Q(0), Q(1, 10), Q(1, 4), Q(1, 2))]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
