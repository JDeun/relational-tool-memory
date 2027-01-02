"""Clarify a masked request only when valid answers can differ."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

MASKS = tuple(product(range(2), repeat=3))
CODES = tuple(tuple(map(int, c)) for c in ("000", "011", "101", "110", "111"))
ALL = tuple(range(5))


def task(c, u, b):
    return (c, u, b, u ^ b, c ^ u)


def visible(i, mask):
    return tuple(
        j
        for j in ALL
        if all(m or a == b for m, a, b in zip(mask, CODES[i], CODES[j], strict=True))
    )


def probability(mask):
    return Q(3 ** (3 - sum(mask)), 64)


def split(ids):
    for pos in range(3):
        groups = tuple(tuple(i for i in ids if CODES[i][pos] == z) for z in range(2))
        if all(groups):
            yield pos, groups


@cache
def exact(ids, values):
    if len({values[i] for i in ids}) == 1:
        return 0, 0
    options = []
    for _, (a, b) in split(ids):
        x = exact(a, values)
        y = exact(b, values)
        options.append((len(ids) + x[0] + y[0], 1 + max(x[1], y[1])))
    return min(options)


def expected(values):
    visits = Q()
    worst = 0
    for mask in MASKS:
        for ids in {visible(i, mask) for i in ALL}:
            n, d = exact(ids, values)
            visits += probability(mask) * n / 5
            worst = max(worst, d)
    return {"rate": str(visits), "worst": worst}


if __name__ == "__main__":
    rows = [expected(task(*s)) for s in MASKS]
    print(
        json.dumps(
            {
                "kind": expected(ALL),
                "answer": rows,
                "avg": str(sum(Q(t["rate"]) for t in rows) / 8),
            },
            sort_keys=True,
        )
    )
