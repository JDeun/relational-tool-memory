"""What paired observations can identify when address and sensor noise vary."""

import json
from fractions import Fraction as Q
from itertools import product
from math import isqrt

B = (0, 1)
H = tuple(product(B, repeat=2))
A = (Q(1, 4), Q(1, 4), Q(1, 8))
Z = (Q(1, 8), Q(1, 4), Q(1, 4))
WORLDS = (A, Z)


def wire(world, h):
    d = world[2]
    return (d if h[0] != h[1] else 1 - d) / 2


def reports(world, arms):
    def mass(bits):
        total = Q(0)
        for h in H:
            v = wire(world, h)
            for i, b in zip(arms, bits, strict=True):
                v *= world[i] if b != h[i] else 1 - world[i]
            total += v
        return total

    return {row: mass(row) for row in product(B, repeat=len(arms))}


def sqrt(t):
    v = Q(isqrt(t.numerator), isqrt(t.denominator))
    assert v**2 == t
    return v


def moment(table, i, j):
    return sum(w * (1 if row[i] == row[j] else -1) for row, w in table.items())


def identify(t):
    a = sqrt(moment(t, 0, 1))
    b = sqrt(moment(t, 2, 3))
    if not a * b:
        return None
    return (1 - a) / 2, (1 - b) / 2, (1 - moment(t, 0, 2) / (a * b)) / 2


def shared(world):
    # Same error on the two probes of each channel, fresh across channels.
    return {(a, a, b, b): v for (a, b), v in reports(world, B).items()}


def study():
    short = [reports(w, B) for w in WORLDS]
    assert short[0] == short[1]
    long = [reports(w, (0, 0, 1, 1)) for w in WORLDS]
    tv = sum(abs(long[0][k] - long[1][k]) for k in long[0]) / 2
    assert tv > 0
    cases = []
    for w in product(
        (Q(0), Q(1, 8), Q(1, 4), Q(1, 2)),
        (Q(0), Q(1, 4), Q(1, 2)),
        (Q(0), Q(1, 8), Q(1, 2), Q(7, 8), Q(1)),
    ):
        t = reports(w, (0, 0, 1, 1))
        v = identify(t)
        assert v == (None if Q(1, 2) in w[:2] else w)
        cases.append(v)
    assert shared(A) == shared(Z)
    return {
        "worlds": WORLDS,
        "one": list(short[0].values()),
        "tv": tv,
        "valid": sum(v is not None for v in cases),
        "singular": cases.count(None),
        "wrong": identify(shared(A)),
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
