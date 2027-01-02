"""Exact first-passage check for a mixture over unbounded starting times."""

import json
from fractions import Fraction as Q
from itertools import product
from math import prod

FACTOR = (Q(1, 5), Q(1), Q(9, 5))


def step(prev, k, f):
    mix, plain, reset = prev
    return ((mix - Q(1, k + 1)) * f + Q(1, k + 1), plain * f, max(reset, 1) * f)


def trajectory(seq):
    out = []
    prev = (Q(1),) * 3
    for i, x in enumerate(seq, 1):
        prev = step(prev, i, FACTOR[x + 1])
        out.append(prev)
    return out


def study():
    counts = [0] * 3
    totals = [0] * 3
    first = {}
    for seq in product((-1, 0, 1), repeat=8):
        rows = trajectory(seq)
        w = 2 ** seq.count(0)
        for j in range(3):
            totals[j] += w * rows[-1][j]
            counts[j] += w * int(any(row[j] >= 20 for row in rows))
        if seq in ((1,) * 8, (-1,) * 8, (0,) * 8):
            first[str(seq[0])] = [
                next((k for k, z in enumerate(rows, 1) if z[j] >= 20), None)
                for j in range(3)
            ]
        assert rows[-1][0] == Q(1, 9) + sum(
            Q(1, k * (k + 1)) * prod(FACTOR[x + 1] for x in seq[k - 1 :])
            for k in range(1, 9)
        )
    return {
        "expected": [str(v / 4**8) for v in totals],
        "false": [str(Q(v, 4**8)) for v in counts],
        "copies": first,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
