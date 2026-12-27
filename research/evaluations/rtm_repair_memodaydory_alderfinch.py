"""Exact answer certificates and sensitivity to correcting one observation."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product

import rtm_repair_memodaydory_sunquail as s

DEN = 3 * s.Z**2


def classify(t):
    a, b, c, d = t
    return int(a + b < c + d) * 2 + int(a + c < b + d)


def labels(rows):
    u = s.plus(rows)
    # Current F is positive with probability 3/4.
    v = tuple(3 * x + y for x, y in zip(u, u[::-1], strict=True))
    return (
        classify(v),
        v.index(max(v)),
        list(map(sum, rows)).index(max(map(sum, rows))),
    )


@cache
def data():
    out = {}
    for key in product(range(4), repeat=6):
        log = tuple(s.PAIRS[i] for i in key)
        rows = tuple(s.mass(log, t) for t in s.TAU)
        out[key] = (sum(map(sum, rows)), labels(rows))
    assert sum(x[0] for x in out.values()) == DEN
    return out


def maskset(size):
    groups = defaultdict(list)
    for key in data():
        groups[key[6 - size :]].append(key)
    return groups


def suffix():
    metrics = []
    prior = [0] * 3
    for size in range(7):
        mass = [0] * 3
        errors = [0] * 3
        for group in maskset(size).values():
            z = sum(data()[k][0] for k in group)
            for j in range(3):
                counts = defaultdict(int)
                for k in group:
                    prob, ans = data()[k]
                    counts[ans[: j + 1]] += prob
                mass[j] += z * int(len(counts) == 1)
                errors[j] += z - max(counts.values())
        assert all(v >= w for v, w in zip(mass, prior, strict=True))
        metrics.append(
            {
                "size": size,
                "stop": [
                    float(Q(v - w, DEN)) for v, w in zip(mass, prior, strict=True)
                ],
                "mismatch": [float(Q(x, DEN)) for x in errors],
            }
        )
        prior = mass
    return metrics


def edits(key):
    for i in range(6):
        for bit in (1, 2):
            yield i, key[:i] + (key[i] ^ bit,) + key[i + 1 :]


def study():
    count = [[0] * 3 for _ in range(6)]
    for key, (_, label) in data().items():
        for i, other in edits(key):
            for j in range(3):
                count[i][j] += int(data()[other][1][j] != label[j])
    m = suffix()
    return {
        "sizes": m,
        "sensitivity": count,
        "length": [sum(t["size"] * t["stop"][j] for t in m) for j in range(3)],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
