"""Exact weighted frontier with two different questions and no answer sharing."""

import json
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_oaktit as o

WORLDS = (
    ((2, 3, 5), (4, 11, 13, 12)),
    ((5, 4, 3), (12, 9, 13, 10)),
    ((1, 1, 1), (0, 13, 13, 13)),
    ((1, 2, 1), (15, 12, 10, 11)),
)
ANS = tuple(product((0, 1), repeat=3))


def row(prior, law, i):
    a = o.mass(law, i)
    return tuple(
        Q(prior[j] * sum(a[2 * j : 2 * j + 2]), sum(prior) * 32**7) for j in range(3)
    )


def score(r, d):
    count = [sum(v == (j == k) for j, v in enumerate(d)) for k in range(3)]
    return sum(x * n / 3 for x, n in zip(r, count)), sum(
        x * n * (n - 1) / 6 for x, n in zip(r, count)
    )


def rule(r, weight):
    best = max(r)
    k = r.index(best)
    return tuple(int(i == k and (3 - weight) * best > sum(r)) for i in range(3))


def study():
    rows = []
    for prior, law in WORLDS:
        hist = [row(prior, law, j) for j in range(64)]
        assert sum(map(sum, hist)) == 1
        metrics = []
        for i in range(5):
            weight = Q(i, 4)
            single = pair = abstained = Q(0)

            def value(m, w=weight):
                return w * m[0] + (1 - w) * m[1]

            for r in hist:
                d = rule(r, weight)
                v = score(r, d)
                assert value(v) == max(value(score(r, q)) for q in ANS)
                single += v[0]
                pair += v[1]
                abstained += sum(r) * (not any(d))
            metrics.append(
                {
                    "alpha": str(weight),
                    "single": str(single),
                    "pair": str(pair),
                    "none": str(abstained),
                }
            )
        rows.append(metrics)
    return rows


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
