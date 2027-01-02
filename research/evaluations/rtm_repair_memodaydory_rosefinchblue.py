"""Changing execution versus changing reports with paired interventions."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import prod

SIGNS = (1, -1)
WORLDS = tuple(product(("E", "M"), SIGNS))
START = (1,) * 4
MODES = ("V", "C", "S")


def noise(x):
    return 2 + x


def outcomes(action):
    return (0,) if action == "N" else SIGNS


def emit(world, e, m, f):
    cause, h = world
    v = e * (h if cause == "E" else 1)
    report = m * (h if cause == "M" else 1)
    return v * report, {
        "N": 0,
        "V": v,
        "C": f * (h if cause == "M" else 1),
        "S": report,
    }


def enum(world, r, a, o):
    value = 0
    for row in product(SIGNS, repeat=3):
        obs, probes = emit(world, *row)
        if (obs, probes[a]) == (r, o):
            value += prod(noise(i) for i in row)
    return value


@cache
def weights(r, a, o):
    assert o in outcomes(a)

    def one(c, h):
        y = h if c == "E" else 1
        m = h * y
        p = 4 + r * h
        if a == "N":
            return 8 * p
        if a == "C":
            return 2 * p * noise(o * m)
        v = o if a == "V" else r * o
        return 4 * noise(v * y) * noise(r * v * m)

    return tuple(one(*w) for w in WORLDS)


def observe(s, r, a="N", o=0):
    return tuple(v * w for v, w in zip(s, weights(r, a, o), strict=True))


def advance(s, flip=1):
    return tuple((8 - flip) * v + flip * s[i ^ 1] for i, v in enumerate(s))


def step(s, r, a="N", o=0, flip=1):
    return advance(observe(s, r, a, o), flip)


def cause(s):
    return sum(s[:2]), sum(s[2:])


def follow(seq, start=START, flip=1):
    s = start
    for r in seq:
        s = step(s, r, flip=flip)
    return s


def trial():
    for i, w in enumerate(WORLDS):
        for a in ("N", *MODES):
            for r in SIGNS:
                values = [weights(r, a, o)[i] for o in outcomes(a)]
                assert sum(values) == weights(r, "N", 0)[i]
                assert values == [enum(w, r, a, o) for o in outcomes(a)]
    errors = 0
    for n in range(1, 9):
        for x in product(SIGNS, repeat=n):
            e, m = cause(follow(x))
            errors += int(e != m)
    assert not errors

    def tv(r, a):
        z = cause(observe(START, r))[0]
        c = tuple(cause(observe(START, r, a, o)) for o in outcomes(a))
        return Q(sum(abs(e - m) for e, m in c), 2 * z)

    rows = {a: [tv(r, a) for r in SIGNS] for a in ("N", *MODES)}
    fixed = {a: Q(1, 2) + sum(v) / 4 for a, v in rows.items()}

    def adaptive(modes):
        return Q(1, 2) + sum(max(rows[a][i] for a in modes) for i in (0, 1)) / 4

    return {
        "histories": sum(2**i for i in range(1, 9)),
        "errors": errors,
        "tv": rows,
        "fixed": fixed,
        "adaptive": adaptive("VC"),
        "shared": adaptive("VS"),
    }


if __name__ == "__main__":
    print(json.dumps(trial(), default=str, sort_keys=True))
