"""Integrate causal, timing and operational accuracy for every pair of check times."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, product

from rtm_repair_memodaydory_sunquail import PAIRS, TAU, S, Z, mass, metrics, plus

KEYS = ("individual", "pair", "time", "cause", "current")
TIMES = tuple(combinations(range(2, 7), 2))
DEN = 3 * Z**2 * 64


@cache
def weights(i, j, u, v):
    rows = []
    for t in TAU:
        p = n = same = 0
        for a, b in PAIRS:
            w = (3 if (a if i < t else b) == u else 1) * (
                3 if (a if j < t else b) == v else 1
            )
            p += w * (b == 1)
            n += w * (b == -1)
            same += w * (a == b)
        rows.append((p, n, same))
    return rows


def score(blocks, i, j, u):
    rows = []
    for v in S:
        z = [0] * 4
        point = []
        cause = sensor = 0
        for m, (p, n, s) in zip(blocks, weights(i, j, u, v), strict=True):
            size = sum(m)
            point.append(size * (p + n))
            cause += size * s
            sensor += size * p
            for k in range(4):
                z[k] += m[k] * p + m[3 - k] * n
        total = sum(point)
        assert sum(z) == total
        x, y = metrics(z)
        rows.append(
            (
                x,
                y,
                max(point),
                max(cause, total - cause),
                max(sensor, total - sensor),
                total,
            )
        )
    return plus(rows)


def summary(stats):
    assert stats[-1] == DEN
    return {
        k: Q(y, DEN * (1 + (k == "individual")))
        for k, y in zip(KEYS, stats[:-1], strict=True)
    }


def logs():
    for log in product(PAIRS, repeat=6):
        yield log, tuple(mass(log, t) for t in TAU)


def study():
    acc = {k: [0] * 6 for k in TIMES}
    for _, blocks in logs():
        for i, j in TIMES:
            for u in S:
                t = score(blocks, i, j, u)
                acc[i, j] = plus([t, acc[i, j]])
    return [dict(i=i, j=j, **summary(v)) for (i, j), v in acc.items()]


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
