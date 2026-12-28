"""Exact terminal projection for an exchangeable change kernel."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb

A = ((1, 1, 1), (1, -1, -1), (-1, 1, -1))


def transition(row, band):
    n = len(row)
    for nxt in product((-1, 1), repeat=n):
        k = sum(x != y for x, y in zip(row, nxt, strict=True))
        yield nxt, band[k] / comb(n, k)


def trial(band):
    n = len(band) - 1
    lag = 1 - 2 * sum(k * p for k, p in enumerate(band)) / n
    checked = 0
    for signs in product((-1, 1), repeat=n):
        cases = list(transition(signs, band))
        assert sum(p for _, p in cases) == 1
        for j in range(n):
            expected = sum(p * row[j] for row, p in cases)
            for k in range(3):
                for task in A:
                    assert expected * task[k] == lag * signs[j] * task[k]
                    checked += 1
    return [lag, checked]


def study():
    return [trial([Q(j == k) for j in range(5)]) for k in range(5)] + [
        trial([Q(i, 20) for i in (11, 4, 1, 1, 3)])
    ]


if __name__ == "__main__":
    print(json.dumps(study(), default=str))
