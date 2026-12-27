"""Compare a present paired audit with one more observation of the past."""

import json
from itertools import product
from math import exp, fsum, log
from random import Random

SEEDS = range(40101001, 40101013)
GRID = list(product((-0.6, 0.6), (1 / 9, 2 / 7), (0.0, 1 / 3, 2 / 3, 1.0)))


def distribution(m, current):
    k, error, h = m
    t = k * (1 - h) - h
    paths = [(0.5, 0.5)]
    for lam in (1.0, k, k, k * t, 1.0) if current else (1.0, k, k, k, t):
        nxt = []
        for a, b in paths:
            hi = (a + b + lam * (b - a)) / 2
            lo = a + b - hi
            nxt.extend([(lo * (1 - error), hi * error), (lo * error, hi * (1 - error))])
        paths = nxt
    probs = [a + b for a, b in paths]
    assert abs(sum(probs) - 1.0) < 1e-12
    return probs


TABLE = [[distribution(g, j) for j in (False, True)] for g in GRID]


def infer(hist, no_switch=False):
    scores = [
        fsum(n * log(d) for n, d in zip(hist, t[0], strict=True))
        if not no_switch or m[2] == 0
        else -float("inf")
        for m, t in zip(GRID, TABLE, strict=True)
    ]
    best = max(scores)
    v = [exp(s - best) for s in scores]
    norm = sum(v)
    return [
        [
            fsum(w * t[j][k] for w, t in zip(v, TABLE, strict=True)) / norm
            for k in range(32)
        ]
        for j in (0, 1)
    ]


def payoff(a, b, x, y):
    if abs(b - a) < 1e-13:
        return (x + y) / 2
    return y if b > a else x


def test(fit, truth):
    a, b = fit
    x, y = truth

    def pairs(m, n, j):
        return payoff(m[j], m[j + 1], n[j], n[j + 1]) + payoff(
            m[j + 2], m[j + 3], n[j + 2], n[j + 3]
        )

    old = now = smart = none = choose = 0.0
    for i in range(0, 32, 4):
        prev = pairs(a, x, i)
        current = pairs(b, y, i)
        old += prev
        now += current
        none += payoff(
            b[i] + b[i + 2], b[i + 1] + b[i + 3], y[i] + y[i + 2], y[i + 1] + y[i + 3]
        )
        if pairs(a, a, i) > pairs(b, b, i) + 1e-13:
            choose += sum(x[i : i + 4])
            smart += prev
        else:
            smart += current
    return {
        "past": old,
        "present": now,
        "smart": smart,
        "no_extra": none,
        "choose_past": choose,
        "only": sum(y[::4]) + sum(y[3::4]),
    }


def study(seeds=SEEDS):
    rows = []
    for i, m in enumerate(GRID):
        true = TABLE[i]
        oracle = test(true, true)
        row = {"model": m, "oracle": oracle}
        samples = [
            Random(s + i * 100).choices(range(32), weights=true[0], k=512)
            for s in seeds
        ]
        for n in (32, 512):
            scores = []
            for sample in samples:
                hist = [sample[:n].count(j) for j in range(32)]
                policy = test(infer(hist), true)
                policy["stationary"] = test(infer(hist, True), true)["present"]
                assert policy["smart"] <= oracle["smart"] + 1e-12
                scores.append(policy)
            row[str(n)] = {
                k: fsum(t[k] for t in scores) / len(scores) for k in scores[0]
            }
        rows.append(row)
    return rows


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
