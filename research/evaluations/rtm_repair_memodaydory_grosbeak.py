"""GROSBEAK. Support bounds on paired Gaussian success, without sharing inputs."""

import itertools
import json
from functools import lru_cache
from math import atanh, erfc, exp, hypot, pi, sqrt, tanh


def cdf(x):
    return erfc(-x / sqrt(2)) / 2


def shift(z, w):
    return z * w if abs(w) == 1 else atanh(w * tanh(z))


def mix(p, r):
    return p * r[0] + (1 - p) * r[1]


def pair(p, r):
    return mix(p, [x * x for x in r])


@lru_cache(maxsize=128)
def measured(a, b, q):
    if q == 0.5:
        return (cdf(a), cdf(a))
    if q < 0.5:
        return measured(a, b, 1 - q)[::-1]
    n = 1024
    w = 2 * q - 1
    plus = minus = 0.0
    for i in range(n + 1):
        x = 18 * i / n - 9
        h = shift(b * b + b * x, w) / a
        weight = (1 if i in (0, n) else (4 if i % 2 else 2)) * exp(-x * x / 2)
        plus += weight * cdf(a + h)
        minus += weight * cdf(a - h)
    return tuple(t * 6 / (n * sqrt(2 * pi)) for t in (plus, minus))


def bounds(a, b, n=16384, steps=256):
    axis = [18 * i / n - 9 for i in range(n + 1)]
    mass = [cdf(x) for x in axis]
    cells = [t - s for s, t in itertools.pairwise(mass)]
    tail = 2 * cdf(-9)
    grid = [b * b + b * x for x in axis]
    th = [tanh(z) for z in grid]
    data = {}
    for j in range(steps // 2, steps + 1):
        w = 2 * j / steps - 1
        h = [z / a for z in grid] if w == 1 else [atanh(w * t) / a for t in th]
        pos = [cdf(a + t) for t in h]
        neg = [cdf(a - t) for t in h]

        def dot(points):
            return sum(x * y for x, y in zip(cells, points, strict=True))

        lo = (dot(pos[:-1]), dot(neg[1:]))
        hi = (dot(pos[1:]) + tail, dot(neg[:-1]) + tail)
        data[j] = (lo, hi)
        data[steps - j] = (lo[::-1], hi[::-1])
    return [data[i] for i in range(steps + 1)]


def chord(p, x, y, lo, hi):
    slope = (hi - lo) / (y - x)
    c = lo - slope * x
    a = c + slope

    def score(q):
        return (a * q + c * (1 - q)) ** 2 / (q * q / p + (1 - q) ** 2 / (1 - p))

    choices = [x, y]
    if a > 0 and c > 0:
        pivot = p * a / (p * a + (1 - p) * c)
        if x < pivot < y:
            choices.append(pivot)
    return max(map(score, choices))


def solve(a, b, p, table):
    n = len(table) - 1
    upper = [mix(j / n, row[1]) for j, row in enumerate(table)]
    ceiling = max(
        chord(p, i / n, (i + 1) / n, upper[i], upper[i + 1]) for i in range(n)
    )
    lower, j = max((pair(p, row[0]), j) for j, row in enumerate(table))
    assert lower <= ceiling + 1e-12

    def metrics(q, r):
        return {
            "q": q,
            "rates": r,
            "single": mix(p, r),
            "pair": pair(p, r),
            "independent": mix(p, r) ** 2,
        }

    def resp(q):
        for _ in range(64):
            r = measured(a, b, q)
            q = p * r[0] / mix(p, r)
        return metrics(q, measured(a, b, q))

    w = 2 * p - 1
    linear = [cdf((a * a + g * w * b * b) / hypot(a, w * b)) for g in (1, -1)]
    best = metrics(j / n, measured(a, b, j / n))
    single = metrics(p, measured(a, b, p))
    local = resp(p)
    assert (
        max(z["pair"] for z in (local, best, single, metrics(p, linear)))
        <= ceiling + 1e-10
    )
    return {
        "p": p,
        "single": single,
        "best_grid": best,
        "fixed": local,
        "linear": metrics(p, linear),
        "lower": lower,
        "upper": ceiling,
        "gap": ceiling - lower,
        "above_single": lower - pair(p, table[round(n * p)][1]),
        "passes": ceiling - lower <= 0.001,
    }


def study():
    out = []
    for a, b in ((1.0, 2.0), (0.25, 2.0), (0.5, 1.0), (0.75, 1.5)):
        grid = bounds(a, b)
        density = exp(-a * a / 2) / sqrt(2 * pi)
        low = density * (2 * cdf(b) - 1) ** 2 / a
        out.append(
            {
                "a": a,
                "b": b,
                "c_lower": low,
                "c_upper": density / a,
                "neutral": cdf(a),
                "local_min": low > cdf(a),
                "local_max": density / a < cdf(a),
                "rows": [
                    solve(a, b, p, grid) for p in (0.5, 0.5625, 0.625, 0.75, 0.875)
                ],
            }
        )
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
