"""Decision value of learning common errors under noisy report contents."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb

L = Q(1, 8)
H = 1 - L


def worlds(t):
    for a, b, c, i in product((L, H), (L, H), (1 - t, t), range(5)):
        p = Q(i, 4)

        def pred(q, a=a, b=b, c=c, p=p):
            if_zero = q * c + (1 - q) * a + (1 - q) * c + q * b
            if_one = q * b + (1 - q) * c + (1 - q) * a + q * c
            return ((1 - p) * if_zero + p * if_one) / 2

        yield pred(L), pred(H), c


def evidence(n):
    for k in range(n + 1):
        yield Q(comb(n, k) * 7 ** (n - k), 2 * 8**n), Q(comb(n, k) * 7**k, 2 * 8**n)


def score(x):
    return max(x, 1 - x)


def run(t):
    rows = list(worlds(t))
    n = len(rows)
    third = sum((a + b) / 2 if c > Q(1, 2) else 1 - (a + b) / 2 for a, b, c in rows) / n
    ignore = sum(score((a + b) / 2) for a, b, _ in rows) / n
    oracle = sum(score(a) + score(b) for a, b, _ in rows) / (2 * n)
    by = {}
    for count in (0, 1, 3, 5, 9):
        val = (
            sum(
                max(x * a + y * b, x * (1 - a) + y * (1 - b))
                for a, b, _ in rows
                for x, y in evidence(count)
            )
            / n
        )
        assert ignore <= val <= oracle
        by[str(count)] = str(val - ignore)
    return {
        "third": str(third),
        "ignore": str(ignore),
        "oracle": str(oracle),
        "gain": by,
    }


if __name__ == "__main__":
    print(json.dumps({str(Q(i, 8)): run(Q(i, 8)) for i in range(4, 9)}, sort_keys=True))
