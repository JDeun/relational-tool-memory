"""BOBWHITE. Finite exact expected values for one intervention."""

import json
from fractions import Fraction as F
from itertools import product

SIG = (-1, 1)
LATENT = tuple((g, a, b, a if g == 1 else b) for g, a, b in product(SIG, repeat=3))
STRENGTH = ((7, 6, 6, 3), (4, 7, 7, 2), (6, 4, 4, 5))
OPTIONS = (-7, -3, 0, 3, 7)
ACTIONS = range(4)
MASS = 16**3


def prior(i, x, y):
    return [(8 + (2 * i - 8) * g) * (8 + x * a) * (8 + y * b) for g, a, b, t in LATENT]


def read(w, r, j, v):
    return [u * (8 + v * r[j] * h[j]) for u, h in zip(w, LATENT, strict=True)]


def moment(w, j=3):
    return sum(u * h[j] for u, h in zip(w, LATENT, strict=True))


def hit(w):
    return (sum(w) + abs(moment(w))) // 2


def values(w, r):
    return [sum(hit(read(w, r, j, v)) for v in SIG) for j in ACTIONS]


def choose(seq):
    return max(range(len(seq)), key=seq.__getitem__)


def forecast(i, x, y, r):
    mean = (i * x + (8 - i) * y) * 8
    prod = (
        r[0] * (i * x - (8 - i) * y) * 8,
        r[1] * (64 * i + (8 - i) * x * y),
        r[2] * (64 * (8 - i) + i * x * y),
        r[3] * 512,
    )
    return [(4096 + max(abs(mean) * 8, abs(z))) * 8 for z in prod]


def cases():
    return product(range(1, 8), OPTIONS, OPTIONS)


def run(r):
    count = positive = ties = 0
    choices = [0] * 4
    score = [0] * 4
    total = base = 0
    for i, x, y in cases():
        w = prior(i, x, y)
        assert sum(w) == MASS
        scores = values(w, r)
        assert scores == forecast(i, x, y, r)
        j = choose(scores)
        choices[j] += 1
        count += 1
        positive += max(scores) > 16 * hit(w)
        ties += scores.count(max(scores)) > 1
        total += max(scores)
        base += 16 * hit(w)
        score = [t + s for t, s in zip(score, scores, strict=True)]
    den = MASS * 16 * count
    return {
        "count": count,
        "positive": positive,
        "ties": ties,
        "choices": choices,
        "best": str(F(total, den)),
        "base": str(F(base, den)),
        "fixed": [str(F(z, den)) for z in score],
    }


def study():
    return [run(r) for r in STRENGTH]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
