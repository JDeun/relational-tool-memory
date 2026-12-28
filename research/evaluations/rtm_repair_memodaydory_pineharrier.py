"""Minimax identification under archival corruption and recovery."""

import json
from functools import cache
from itertools import combinations

NAMES = ("M", "T", "C00", "C01", "C10", "C11")


def row(name, copy=False, recovered=False):
    m = name == "M"
    c = name.startswith("C")
    u, v = map(int, name[1:] if c else "00")

    def fresh(a, b, z):
        return int(c and not recovered) * (a * b ^ u * b * z ^ v * a * z)

    return (int(copy or not m), fresh(1, 1, 0), fresh(0, 1, 1), fresh(1, 0, 1)), fresh(
        1, 1, 1
    )


def measures(table, goal):
    ids = tuple(range(len(goal)))

    def split(s, a):
        return tuple(tuple(i for i in s if table[i][a] == bit) for bit in (0, 1))

    @cache
    def depth(s):
        if len({goal[i] for i in s}) <= 1:
            return 0
        cost = [99]
        for a in range(4):
            p = split(s, a)
            if all(p):
                cost.append(1 + max(depth(k) for k in p))
        return min(cost)

    diffs = [
        sum(1 << a for a in range(4) if table[i][a] != table[k][a])
        for i, k in combinations(ids, 2)
        if goal[i] != goal[k]
    ]
    fixed = [m for m in range(16) if all(m & d for d in diffs)]
    size = min((m.bit_count() for m in fixed), default=None)
    return {
        "depth": depth(ids) if depth(ids) < 99 else None,
        "sets": [m for m in fixed if m.bit_count() == size],
        "ambiguous": diffs.count(0),
    }


def trial(copy, recovered):
    table, target = zip(*(row(k, copy, recovered) for k in NAMES), strict=True)
    return {
        "cause": measures(table, [k[0] for k in NAMES]),
        "detail": measures(table, NAMES),
        "answer": measures(table, target),
        "change": measures(table[2:], target[2:]),
    }


def study():
    return {
        mode: trial(*arg)
        for mode, arg in {
            "clean": (False, False),
            "copy": (True, False),
            "recovery": (False, True),
        }.items()
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
