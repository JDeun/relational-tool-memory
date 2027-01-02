"""HAFNIUM. Predict after calibrating two kinds of drift without target labels."""

import json
from fractions import Fraction as F
from functools import lru_cache
from itertools import product

import rtm_repair_memodaydory_radon as r

LEVELS = (F(1, 8), F(1, 2), F(7, 8))
WORLDS = tuple(product(LEVELS, repeat=2))
CASES = tuple(product(range(5), range(2), range(2)))
KEYS = tuple((i, j, i * j, k) for i, j, k in r.TRUTH)
NAMES = ("hit", "joint", "squared", "invalid")


def taps(source, a, b):
    x, y = 1 - 2 * a, 1 - 2 * b
    return {"N": x * y / 4, "P": x / 4, "C": 4 * y / 9}[source]


def calibrate(condition, observation):
    a, b = condition
    if len(observation) == 1:
        return r.likelihood(16, observation[0], taps("N", a, b))
    i, j = observation
    return r.likelihood(8, i, taps("P", a, b)) * r.likelihood(8, j, taps("C", a, b))


def transition(a, b):
    return ((1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b)


def mix(weights, columns):
    return tuple(
        sum(w * x for x, w in zip(col, weights, strict=True))
        for col in zip(*columns, strict=True)
    )


@lru_cache(None)
def estimate(observation, mode=False):
    likelihood = tuple(calibrate(c, observation) for c in WORLDS)
    if mode:
        # A tie favors the first pair of rates in increasing lexicographic order.
        return transition(*WORLDS[likelihood.index(max(likelihood))])
    weights = tuple(z / sum(likelihood) for z in likelihood)
    # N-only evidence can couple the two switches. Average their joint kernels.
    return mix(weights, [transition(*c) for c in WORLDS])


def shifted(weights, flip):
    return tuple(weights[i ^ flip] for i in range(4))


def summarize(joint):
    return (sum(joint), *mix(joint, KEYS))


@lru_cache(None)
def panel():
    rows = []
    for n, p, c in CASES:
        source = r.belief(n, 1, p, 1, c)
        for q in r.TARGETS:
            corners = tuple(r.expand(shifted(source, i), *q) for i in range(4))
            rows.append((corners, tuple(map(summarize, corners))))
    for i in range(4):
        assert sum(t[i][0] for _, t in rows) == 1
    return rows


def choose(joint):
    mass, *total = summarize(joint)
    means = tuple(x / mass for x in total)
    options = tuple((1,) if x > 0 else (-1,) if x < 0 else r.SIGNS for x in total)
    prob = dict(zip(KEYS, joint, strict=True))
    prediction = max(product(*options), key=lambda row: (prob.get(row, 0), row))
    return prediction, means


@lru_cache(None)
def evaluate(kernel):
    # Expected scores are linear in the true flip probabilities at fixed decisions.
    rows = [[F(0) for _ in NAMES] for _ in range(4)]
    for corners, columns in panel():
        signs, means = choose(mix(kernel, corners))
        idx = KEYS.index(signs) if signs in KEYS else None
        sq = sum(x * x for x in means)
        for i, (mass, *totals) in enumerate(columns):
            rows[i][0] += (
                mass / 2 + sum(q * t for q, t in zip(signs, totals, strict=True)) / 8
            )
            if idx is not None:
                rows[i][1] += corners[i][idx]
            else:
                rows[i][3] += mass
            rows[i][2] += (
                mass * (1 + sq / 4)
                - sum(q * t for q, t in zip(means, totals, strict=True)) / 2
            )
    return rows


def score(condition, key):
    true = transition(*condition)
    fixed = {
        "true": true,
        "trust": transition(F(0), F(0)),
        "ignore": transition(F(1, 2), F(1, 2)),
    }
    if key in fixed:
        return mix(true, evaluate(fixed[key]))
    pairs = (
        tuple(product(range(17)))
        if key == "natural"
        else tuple(product(range(9), repeat=2))
    )
    prob = tuple(calibrate(condition, pair) for pair in pairs)
    assert sum(prob) == 1
    return mix(
        prob, [mix(true, evaluate(estimate(pair, key == "mode"))) for pair in pairs]
    )


def run():
    result = {}
    for key in ("true", "trust", "ignore", "natural", "mode", "posterior"):
        rows = [score(c, key) for c in WORLDS]
        table = {
            f"{a},{b}": dict(zip(NAMES, row, strict=True))
            for (a, b), row in zip(WORLDS, rows, strict=True)
        }
        table["mean"] = dict(zip(NAMES, mix((F(1, 9),) * 9, rows), strict=True))
        result[key] = table
    return result


if __name__ == "__main__":
    print(json.dumps(run(), default=str, sort_keys=True))
