"""Exact per-objective ceilings in a delayed selector experiment."""

import json
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import product

SIG = (-1, 1)
PAIRS = ((0, 1), (0, 2), (1, 2))


def ceiling(policy, q, reverse):
    cells = defaultdict(Counter)
    for (u, a, b), ontime in product(product(SIG, repeat=3), range(2)):
        values = (u, a, b)
        i, j = policy if policy is not None else (0, 1 if u > 0 else 2)
        t = a if (u > 0) != reverse else b
        key = i, values[i], j, values[j] if ontime else 0
        cells[key][(t, u * t)] += (q if ontime else 1 - q) / 8
    result = []
    for k in (0, 1):
        result.append(
            sum(
                max(sum(w for z, w in c.items() if z[k] == bit) for bit in SIG)
                for c in cells.values()
            )
        )
    result.append(sum(max(c.values()) for c in cells.values()))
    return result


def study():
    rows = []
    for reverse in (False, True):
        fixed = [ceiling(p, Q(1), reverse) for p in PAIRS]
        adaptive = []
        for j in range(5):
            q = Q(j, 4)
            v = ceiling(None, q, reverse)
            assert v == [Q(1, 2) if reverse else (1 + q) / 2] * 3
            adaptive.append(v)
        rows.append({"fixed": fixed, "adaptive": adaptive})
    return rows


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
