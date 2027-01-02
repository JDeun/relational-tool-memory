"""MARSHBIRD. Normal-mixture prediction and a convex envelope for instrument choice."""

import json
from functools import lru_cache
from itertools import product
from math import atanh, erf, exp, hypot, pi, sinh, sqrt, tanh

AXES = ((1.0, 1.25), (1.0, 2.0), (1.25, 1.0), (0.5, 1.5))


def cdf(x):
    return (1 + erf(x / sqrt(2))) / 2


def shift(z, l):
    return z * l if abs(l) == 1 else atanh(l * tanh(z))


def linear(a, b, l):
    width = hypot(a, l * b)
    return sum((1 + g * l) * cdf((a * a + l * g * b * b) / width) / 2 for g in (-1, 1))


@lru_cache(maxsize=2048)
def accuracy(a, b, l, steps=1024):
    assert steps % 2 == 0 and a > 0 and abs(l) <= 1
    total = 0.0
    for i in range(steps + 1):
        x = -9 + 18 * i / steps
        value = sum(
            (1 + g * l) * cdf(a + shift(g * b * b + b * x, l) / a) / 2 for g in (-1, 1)
        )
        w = 1 if i in (0, steps) else (4 if i % 2 else 2)
        total += w * value * exp(-x * x / 2)
    return (6 / steps) * total / sqrt(2 * pi)


def gap(a, b, l, steps=1024):
    return 0.5 * (2 * accuracy(a, b, l, steps) - 1) - 0.375 * (1 + l) * (
        2 * cdf(hypot(a, b)) - 1
    )


def root(a, b, steps):
    if gap(a, b, 0, steps) < 0:
        return None
    left, right = 0.0, 1.0
    for _ in range(38):
        mid = (left + right) / 2
        if gap(a, b, mid, steps) > 0:
            left = mid
        else:
            right = mid
    return (left + right) / 2


def record(a, b):
    grid = [i / 32 for i in range(-32, 33)]
    errors = [abs(accuracy(a, b, l) - accuracy(a, b, l, 512)) for l in grid]
    analytic = [
        abs(accuracy(a, b, l) - (cdf(a) if l == 0 else cdf(hypot(a, b))))
        for l in (-1, 0, 1)
    ]
    return {
        "a": a,
        "b": b,
        "numerical": max(errors),
        "analytic": max(analytic),
        "delta": [gap(a, b, l) for l in (0, 1)],
        "root": [root(a, b, n) for n in (512, 1024)],
        "linear_gain": max(accuracy(a, b, l) - linear(a, b, l) for l in grid),
        "predictions": [(l, accuracy(a, b, l), linear(a, b, l), cdf(a)) for l in grid],
    }


def study():
    mismatch = 0
    count = 0
    for i, j, k in product(range(-12, 13), range(-12, 13), range(-8, 9)):
        t, z, l = i / 4, j / 4, k / 8
        exact = (1 + l) * sinh(t + z) + (1 - l) * sinh(t - z)
        short = tanh(t) + l * tanh(z)
        mismatch += int((exact > 1e-12) != (short > 1e-12))
        count += 1
    return {
        "grid": count,
        "mismatch": mismatch,
        "test": [record(a, b) for a, b in AXES],
    }


if __name__ == "__main__":
    print(json.dumps(study(), allow_nan=False, sort_keys=True))
