"""RADON. Three moments of a paired source belief suffice for a new case."""

import json
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb

SIGNS = (-1, 1)
TRUTH = tuple(product(SIGNS, repeat=3))
STATES = tuple(product(SIGNS, repeat=2))
TARGETS = tuple(product((-2, 0, 2), SIGNS, SIGNS))
R = F(3, 4)


def likelihood(count, plus, mean):
    if not 0 <= plus <= count or abs(mean) > 1:
        raise ValueError("invalid sign histogram")
    p = (1 + F(mean)) / 2
    return comb(count, plus) * p**plus * (1 - p) ** (count - plus)


def sensor(action, h, d):
    return {"N": F(h * d, 2), "P": F(h, 2), "C": F(2 * d, 3)}[action]


@lru_cache(None)
def belief(nplus, pcount, pplus, ccount, cplus, prior=R):
    rows = []
    for h, d in STATES:
        w = (prior if h == 1 else 1 - prior) / 2
        for action, total, k in zip(
            "NPC", (4, pcount, ccount), (nplus, pplus, cplus), strict=True
        ):
            w *= likelihood(total, k, sensor(action, h, d))
        rows.append(w)
    return tuple(rows)


@lru_cache(None)
def moment(weights):
    if len(weights) != 4 or min(weights) < 0 or not sum(weights):
        raise ValueError("nonzero distribution over H,D required")
    return tuple(
        sum(v * z for v, z in zip(weights, axis, strict=True)) / sum(weights)
        for axis in zip(*[(h, d, h * d) for h, d in STATES], strict=True)
    )


@lru_cache(None)
def channel(x, y, j):
    if (x, y, j) not in TARGETS:
        raise ValueError("invalid current reports")
    up = likelihood(2, 1 + x // 2, F(1, 2))
    down = likelihood(2, 1 + x // 2, -F(1, 2))
    return (up + down) / 8, (up - down) / (up + down), R * y, R * j


def summaries(weights, x, y, j):
    h, d, both = moment(weights)
    base, u, v, t = channel(x, y, j)
    norm = 1 + R * both * u * v
    return base * sum(weights) * norm, (
        t * (u + R * both * v) / norm,
        t * (v * d + R * h * u) / norm,
        (u * v * d + R * h) / norm,
        t,
    )


def expand(weights, x, y, j):
    h, d, both = moment(weights)
    base, u, v, t = channel(x, y, j)
    z = base * sum(weights) / 8
    return tuple(
        z
        * (1 + u * a * w)
        * (1 + t * w)
        * (1 + b * v * w * d + R * h * a * b + R * v * both * a * w)
        for a, b, w in TRUTH
    )


def keys():
    for n in range(5):
        for pc in range(3):
            for p in range(pc + 1):
                for cc in range(3 - pc):
                    for c in range(cc + 1):
                        for case in TARGETS:
                            yield (n, pc, p, cc, c, *case)


def run():
    rows = []
    for key in keys():
        prior = belief(*key[:5])
        case = key[5:]
        obs, means = summaries(prior, *case)
        joint = expand(prior, *case)
        values = [(a, b, a * b, w) for a, b, w in TRUTH]
        assert sum(joint) == obs and min(joint) > 0
        assert all(
            sum(m * q for m, q in zip(joint, col, strict=True)) == obs * mean
            for mean, col in zip(means, zip(*values, strict=True), strict=True)
        )
        rows.append({"key": key, "mass": str(obs), "joint": list(map(str, joint))})
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
