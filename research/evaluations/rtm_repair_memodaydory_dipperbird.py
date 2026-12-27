"""Sampling cadence and opposite next-step decisions."""

import json
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_stormcrow as s


def twins(p, r, e, gaps):
    return [s.law((p, k, e), gaps) for k in (r, -r)]


def study():
    rows = {}
    for step in (1, 2, 3):
        hits = []
        for p, r, e in product(s.P, (Q(1, 4), Q(1, 2)), s.E):
            a, b = twins(p, r, e, (step,) * 3)
            hits.append(a == b)
            assert (a == b) == (step == 2 or e[0] == e[1])
        rows[str(step)] = sum(hits)
    a, b = twins(Q(1, 2), Q(1, 2), s.E[0], (2, 2, 1))
    oracle = blind = opposite = 0
    for seq in product((0, 1), repeat=3):
        x, y = a[seq + (0,)], a[seq + (1,)]
        u, v = b[seq + (0,)], b[seq + (1,)]
        assert x + y == u + v
        opposite += int((x - y) * (u - v) < 0)
        oracle += (max(x, y) + max(u, v)) / 2
        blind += max(x + u, y + v) / 2
    return {
        "tied": rows,
        "opposite": opposite,
        "oracle": str(oracle),
        "blind": str(blind),
        "gap": str(oracle - blind),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
