"""Identify per-jump likelihood and signed prediction using only paired reports."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import isqrt

SIG = (1, -1)
LOGS = tuple(product(SIG, repeat=6))
T = (3, 4, 5)
CONFIG = ((Q(3, 4), Q(1, 2)), (Q(7, 8), Q(3, 4)), (Q(1, 2), Q(7, 8)))
PRIOR = ((2, 5, 3), (5, 2, 1), (1, 0, 3))


def root(v):
    x = Q(isqrt(v.numerator), isqrt(v.denominator))
    assert x * x == v
    return x


def branch(r, t, v, e):
    a = b = Q(1, 2)
    for i, y in enumerate(r, 1):
        if i > 1:
            m = (a + b) / 2
            d = (a - b) * v / 2 * (-1 if t == i else 1)
            a, b = m + d, m - d
        a *= (1 + y * e) / 2
        b *= (1 - y * e) / 2
    return a + b, v * (a - b)


@cache
def block(v, e):
    return {r: tuple(branch(r, t, v, e) for t in T) for r in LOGS}


def weights(r, d):
    return tuple(Q(sum(r[t - 2] * r[t - 1] for t in T if k != t), 2 * d) for k in T)


def flip(r):
    return r[:-1] + (-r[-1],)


def study_one(v, e, law):
    pi = [Q(y, sum(law)) for y in law]
    table = block(v, e)
    mass = {r: sum(pi[k] * x[0] for k, x in enumerate(row)) for r, row in table.items()}
    assert sum(mass.values()) == 1
    d = sum(p * r[0] * r[1] for r, p in mass.items())
    long = sum(p * r[1] * r[4] for r, p in mass.items())
    speed = root(-long / d)
    sensor = root(d / speed)
    assert (speed, sensor) == (v, e)
    w = {r: weights(r, d) for r in LOGS}
    implied = [sum(w[r][i] * mass[r] for r in LOGS) for i in range(3)]
    assert implied == pi
    # Sum over the partner only once per jump component.
    cond = [
        [sum(w[r][i] * table[r][j][0] for r in LOGS) for j in range(3)]
        for i in range(3)
    ]
    assert all(cond[i][j] == int(i == j) for i, j in product(range(3), repeat=2))
    count = changed = 0
    for i, p in enumerate(implied):
        if not p:
            continue
        est = {
            r: sum(pi[j] * table[r][j][0] * cond[i][j] for j in range(3)) / p
            for r in LOGS
        }
        for r, a in est.items():
            b = est[flip(r)]
            signed = speed * r[-1] * (sensor * (a + b) + (a - b) / sensor) / 2
            assert (a, signed) == table[r][i]
            opposite = table[tuple(-x for x in r)][i]
            assert opposite == (a, -signed) and abs(signed) <= speed * a
            count += 1
            changed += int(a != b)
    return {
        "v": v,
        "e": e,
        "prior": pi,
        "d": d,
        "long": long,
        "identified": count,
        "local": changed,
        "negative": min(min(x) for x in w.values()),
    }


def study():
    return [study_one(v, e, law) for v, e in CONFIG for law in PRIOR]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
