"""MARABOU. Exact minimax error constraints at integer agreement thresholds."""

import json
from fractions import Fraction as F
from math import comb


def dist(n, p):
    return [comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]


def choices(n, q):
    a = F(5, 8) * q + F(3, 8) * (1 - q) / 7
    x, y = dist(n, a), dist(n, q)
    left, right = F(1), F(0)
    rows = []
    for i in range(n + 1):
        left -= x[i]
        right += y[i]
        rows.append((max(left, right), i + 1, left, right))
    return rows


def study():
    q = F(13, 16)
    prefix = []
    for n in range(1, 257):
        options = choices(n, q)
        ok = [z for z in options if z[0] <= F(1, 20)]
        if not ok:
            prefix.append(min(options)[0])
            continue
        _, k, a, b = ok[0]
        _, _, a2, b2 = choices(n, F(5, 8))[k - 1]
        return {
            "n": n,
            "threshold": k,
            "errors": [a, b],
            "drift": [a2, b2],
            "best_earlier": min(prefix),
            "tested": n - 1,
        }
    raise AssertionError("No threshold found")


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
