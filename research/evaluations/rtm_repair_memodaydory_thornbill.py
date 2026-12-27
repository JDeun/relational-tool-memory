"""THORNBILL. Expected trust regression risk under a swapped mode law.

Exact integration of latent signs; binomial count averages in binary64.
Only two *marginal* count laws are needed to compare squared risks. We
do not treat pooled and cell-wise predictions as independent.
"""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb, fsum

SIZES = (16, 64, 256, 1024, 1536, 4096, 16384)
LEVEL = (Q(1, 4), Q(3, 4))
SHRINK = (0, 0.25, 0.5, 0.75, 1.0)


@cache
def law(swap):
    mass = {}
    signed = {}
    for mode, deg, oldsign, sign in product((0, 1), (0, 1), (-1, 1), (-1, 1)):
        p = (1 + oldsign * LEVEL[deg]) / 2
        t = sign * LEVEL[deg ^ mode ^ int(swap)]
        for n in range(5):
            old = comb(4, n) * p**n * (1 - p) ** (4 - n) / 16
            key = (mode, abs(2 * n - 4))
            for new, cue in product((-1, 1), repeat=2):
                # Two equal new audits, then the independently assessed response.
                w = old * ((1 + t * new) / 2) ** 2 * (1 + t * cue) / 2
                mass[key] = mass.get(key, Q()) + w
                signed[key] = signed.get(key, Q()) + w * new * cue
    if sum(mass.values()) != Q(21, 32) or sum(signed.values()) != Q(5, 16):
        raise ArithmeticError("joint law not normalized")
    return {k: (mass[k], signed[k] / mass[k]) for k in sorted(mass)}


def pool(law):
    p = sum(a for a, _ in law.values())
    return p, sum(a * b for a, b in law.values()) / p


def weights(n, p):
    if not 0 < p < 1:
        raise ValueError("requires a nondegenerate binomial")
    center = int((n + 1) * p)
    values = [0.0] * (n + 1)
    values[center] = 1.0
    odds = float(p / (1 - p))
    for k in range(center, n):
        values[k + 1] = values[k] * ((n - k) / (k + 1)) * odds
    for k in range(center, 0, -1):
        values[k - 1] = values[k] * (k / (n - k + 1)) / odds
    total = fsum(values)
    return [v / total for v in values]


@cache
def moments(n, p, mean):
    w = weights(n, p)
    m = float(mean)
    # Given k eligible tools, calibrated numerator is a sum of k signs.
    first = fsum(x * k * m / (k + 2) for k, x in enumerate(w))
    second = fsum(
        x * (k * (1 - m * m) + (k * m) ** 2) / (k + 2) ** 2 for k, x in enumerate(w)
    )
    return first, second - first**2


def exact(n, p, m):
    q = (1 + m) / 2
    one = two = Q(0)
    for k in range(n + 1):
        mass = comb(n, k) * p**k * (1 - p) ** (n - k)
        for i in range(k + 1):
            w = mass * comb(k, i) * q**i * (1 - q) ** (k - i)
            predicted = Q(2 * i - k, k + 2)
            one += w * predicted
            two += w * predicted**2
    return one, two - one**2


def risk(n, swap, pooled=False, toward=0.0):
    train, test = law(False), law(swap)
    shared = pool(train)
    bias = variance = 0.0
    for key, (mass, target) in test.items():
        avg, var = moments(n, *(shared if pooled else train[key]))
        pred = (1 - toward) * avg + toward * float(shared[1])
        bias += float(mass) * (pred - float(target)) ** 2
        variance += float(mass) * (1 - toward) ** 2 * var
    return {"biasSquared": bias, "variance": variance, "risk": bias + variance}


def compare(n):
    result = {}
    gaps = []
    for swap in (False, True):
        cells = risk(n, swap)
        combined = risk(n, swap, True)
        gaps.append(cells["risk"] - combined["risk"])
        shrink = {str(f): risk(n, swap, toward=f)["risk"] for f in SHRINK}
        result["swap" if swap else "same"] = {
            "cells": cells,
            "pooled": combined,
            "shrink": shrink,
            "bestShrink": min(shrink, key=shrink.get),
            "cellsMinusPooled": gaps[-1],
        }
    a, b = gaps
    result["tieProbability"] = -a / (b - a) if a != b and a * b <= 0 else None
    return result


def study():
    train = law(False)
    pairs = [pool(train), *train.values()]
    errors = [
        abs(float(a) - b)
        for n in (2, 7, 16)
        for p, m in pairs
        for a, b in zip(exact(n, p, m), moments(n, p, m), strict=True)
    ]
    if max(errors) > 1e-12:
        raise ArithmeticError("binomial integration error")
    return {
        "summary": {n: compare(n) for n in SIZES},
        "maxError": max(errors),
        "parameters": {
            key: {str(k): v for k, v in law(flag).items()}
            for key, flag in (("same", False), ("swap", True))
        },
        "shared": pool(train),
        "note": "Bias squared and variance are weighted by unconditional test cell masses. Disagreeing audits add zero. A positive cellsMinusPooled favors pooling. Shrink uses a population reference unavailable to trained paths. The tie mixes test regimes, not estimates within a regime. No answer or cost claim.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
        )
    )
