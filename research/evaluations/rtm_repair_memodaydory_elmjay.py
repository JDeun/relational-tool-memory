"""A shared noisy response and a copied uncorrected report give different laws."""

import json
from itertools import product
from math import prod

from rtm_repair_memodaydory_duskplover import (
    CELLS,
    SIG,
    Q,
    distribution,
    moments,
    solve,
)

SRC = (Q(2, 5), Q(4, 5), Q(3, 13), Q(13, 14), Q(13, 14), False)
ALT = (Q(4, 5), Q(2, 5), Q(1), Q(1), Q(0), False)


def challenges(p, mode):
    out = {}
    for u in product(SIG, repeat=3):
        for (z, *t), m in zip(CELLS, p, strict=True):
            y = tuple(u[i] * v for i, v in enumerate(t))
            if mode == "raw":
                y = (y[0],) * 3
            if mode == "adjusted":
                y = tuple(v * t[0] for v in u)
            key = z, u, y
            out[key] = out.get(key, Q(0)) + m / 8
    return {k: v for k, v in out.items() if v}


def correct(law):
    q = dict.fromkeys(CELLS, Q(0))
    for (z, u, y), v in law.items():
        q[(z, *(a * b for a, b in zip(u, y, strict=True)))] += v
    return list(q.values())


def study():
    out = {}
    ref = challenges(distribution(*ALT), "split")
    for mode in ("adjusted", "raw", "split"):
        p = challenges(distribution(*SRC), mode)
        q = correct(p)
        cross = [
            sum(v * prod(k[i] for i in pair) for k, v in zip(CELLS, q, strict=True))
            for pair in ((1, 2), (1, 3), (2, 3))
        ]
        assert sum(p.values()) == 1 and (p == ref) == (mode == "adjusted")
        out[mode] = {
            "cross": list(map(str, cross)),
            "tv": str(
                sum(abs(p.get(k, 0) - ref.get(k, 0)) for k in p.keys() | ref.keys()) / 2
            ),
        }
        if mode != "raw":
            choice, est = solve(moments(q))
            assert est == (ALT if mode == "adjusted" else SRC)[:2]
            out[mode].update(mode=choice, answer=list(map(str, est)))
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
