"""Integrate the information that another tool carries about a shared jump."""

import json
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_sunquail as s

WEIGHTS = (3, 2, 1)
LOGS = tuple(product(s.S, repeat=6))
DEN = 6 * s.Z**2


def terms(log):
    raw = [s.chain(log, k) for k in s.TAU]
    return tuple((a - b) * w for (a, b), w in zip(raw, WEIGHTS, strict=True)), tuple(
        a + b for a, b in raw
    )


def dot(x, y):
    return sum(u * v for u, v in zip(x, y, strict=True))


def row(u, v):
    d, x = terms(u)
    _, y = terms(v)
    return dot(d, y), dot([w * m for w, m in zip(WEIGHTS, x, strict=True)], y)


def accuracy(mass):
    return Q(1, 2) + Q(mass, 4 * DEN)


def study():
    own = both = oracle = total = flips = mass = 0
    first = None
    for u in LOGS:
        r = 0
        d, _ = terms(u)
        choices = {}
        for v in LOGS:
            delta, z = row(u, v)
            assert row(u, tuple(-x for x in v)) == (delta, z)
            choices.setdefault(delta >= 0, (v, delta))
            total += z
            r += delta
            both += abs(delta)
            oracle += dot(list(map(abs, d)), terms(v)[1])
            for j in range(6):
                w = v[:j] + (-v[j],) + v[j + 1 :]
                flips += int((row(u, w)[0] >= 0) != (delta >= 0))
        own += abs(r)
        for v in LOGS:
            delta, z = row(u, v)
            if (delta >= 0) != (r >= 0):
                mass += z
        if len(choices) == 2 and first is None:
            first = [u, *choices.values()]
    assert total == DEN and own <= both <= oracle
    return {
        "accuracy": [accuracy(x) for x in (own, both, oracle)],
        "example": first,
        "flip": flips,
        "moved": Q(mass, DEN),
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
