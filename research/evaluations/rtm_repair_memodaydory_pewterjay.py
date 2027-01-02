"""First passage. Bound the path discretization and sum its mass in float64."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import log2, prod

import numpy as np

GRID = 571


@cache
def step(x):
    n = round(log2(x) * GRID)
    # |571 log2(x)-n| < 7/250, including negative increments.
    lhs = x.numerator ** (GRID * 250) << max(0, -250 * n)
    rhs = x.denominator ** (GRID * 250) << max(0, 250 * n)
    assert rhs < lhs * 128 and lhs < rhs * 128
    return n


def weights(a, b, kind):
    full = kind == "full"
    w = Q(1, 2) if full else Q(1, 8)
    v = Q(1, 8) if kind == "adjusted" else Q(1, 2)
    return [
        (Q(1), Q(1, 2) - w),
        (Q(1, 2), a * w),
        (Q(3, 2), (1 - a) * w),
        (1 - v, (1 - b) / 2),
        (1 + v, b / 2),
    ]


def brute(rows, n):
    total = Q(0)
    inc = {}
    for x, p in rows:
        inc[x] = inc.get(x, 0) + p
    for seq in product([x for x, p in inc.items() if p], repeat=n):
        t = 1
        for x in seq:
            t *= x
            if t >= 20:
                total += prod(inc[y] for y in seq)
                break
    return total


def limits(rows, n):
    jumps = {}
    for x, p in rows:
        k = step(x)
        jumps[k] = jumps.get(k, 0) + float(p)
    assert abs(sum(jumps.values()) - 1) < 1.0e-12
    lo, hi = min(jumps), max(jumps)
    h = round(GRID * log2(20))
    assert 2 ** (h - 1) < 20**GRID < 2 ** (h + 1)

    def passprob(sign):
        left = 0
        mass = np.ones(1)
        crossed = 0.0
        out = {}
        for t in range(1, n + 1):
            buf = np.zeros(len(mass) + hi - lo)
            for k, prob in jumps.items():
                if prob:
                    buf[k - lo : k - lo + len(mass)] += prob * mass
            left += lo
            edge = h + sign * (1 + (7 * t + 249) // 250)
            end = min(len(buf), max(0, edge - left))
            crossed += float(buf[end:].sum())
            # Lowest possible future boundary, even if it falls until n.
            floor = h - 1 - (7 * n + 249) // 250 - (n - t) * hi
            skip = min(end, max(0, floor - left))
            mass = buf[skip:end]
            left += skip
            if t in (8, 32, 128, n):
                out[t] = round(crossed, 10)
        return out

    low, high = passprob(1), passprob(-1)
    return {t: [low[t], high[t]] for t in low}


def study():
    out = []
    for a, b in [(8, 7), (7, 7), (4, 7)]:
        result = {}
        for kind in ("unchecked", "adjusted", "full"):
            rows = weights(Q(a, 10), Q(b, 10), kind)
            dist = limits(rows, 512)
            exact = brute(rows, 8)
            assert dist[8][0] - 1.0e-9 <= float(exact) <= dist[8][1] + 1.0e-9
            if a >= b and kind != "unchecked":
                assert dist[512][0] <= 0.05
            result[kind] = [str(exact), dist]
        out.append(result)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
