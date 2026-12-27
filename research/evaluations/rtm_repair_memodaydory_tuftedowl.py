"""Exact conditional sign tests and the cost of excluding weak dependencies."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb, lcm

import rtm_repair_memodaydory_sunquail as s

BUDGETS = (8, 32, 128, 512)


@cache
def baseline():
    single = sum(
        s.metrics(s.plus([s.mass(log, t) for t in s.TAU]))[0]
        for log in product(s.PAIRS, repeat=6)
    )
    return Q(single, 6 * s.Z**2)


@cache
def edge(n, den):
    # reject iff 2*P(null <= min(k,n-k)) <= 1/den.
    if den == 0:
        return (n - 1) // 2
    acc = 0
    for k in range(n // 2 + 1):
        acc += comb(n, k)
        if 2 * acc * den > 2**n:
            return k - 1
    return n // 2


def signs(n, q, p, gates):
    agree = (5 + 3 * p) / 8
    delta = (2 * q - 1) / 4
    v = ((agree + delta) / 2, (agree - delta) / 2, 1 - agree)
    scale = lcm(*(t.denominator for t in v))
    a, b, c = (int(x * scale) for x in v)
    tails = [[0, 0] for _ in gates]
    weights = [1]
    for m in range(n + 1):
        mult = comb(n, m) * c ** (n - m)
        if mult:
            for j, den in enumerate(gates):
                k = edge(m, den)
                if k >= 0:
                    tails[j][0] += mult * sum(weights[m - k :])
                    tails[j][1] += mult * sum(weights[: k + 1])
        if m < n:
            weights = [
                x * a + y * b for x, y in zip([0] + weights, weights + [0], strict=True)
            ]
    return [(Q(x, scale**n), Q(y, scale**n)) for x, y in tails]


def metric(q, p, rates):
    pos, neg = rates
    assert 0 <= pos + neg <= 1
    disagree = (1 - p) * Q(3, 8)
    sensor = (
        (1 - p) * Q(9, 16)
        + p * Q(3, 4)
        + disagree * (Q(1, 2) + (pos - neg) * (2 * q - 1) / 4)
    )
    accuracy = Q(1, 2) + (2 * baseline() - 1) * (sensor - Q(1, 2))
    return [float(v) for v in (pos, neg, sensor, accuracy, disagree * (pos + neg))]


def trial(n, q, p):
    rules = signs(n, q, p, (0, 20))
    data = dict(
        zip(("raw", "test"), rules, strict=True),
        ignore=(0, 0),
        oracle=(int(q > Q(1, 2)), int(q < Q(1, 2))),
    )
    if q == Q(1, 2):
        assert sum(data["test"]) <= Q(1, 20)
    return {
        "n": n,
        "q": q,
        "p": p,
        "stats": {k: metric(q, p, v) for k, v in data.items()},
    }


def study():
    return [
        trial(n, q, p)
        for n, q, p in product(
            BUDGETS, (Q(1, 8), Q(1, 2), Q(9, 16), Q(7, 8)), (Q(0), Q(1, 2), Q(1))
        )
    ]


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
