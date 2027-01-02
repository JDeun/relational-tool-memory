"""Rank of observation channels before and after time or probe removal."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations
from math import gcd

import rtm_repair_memodaydory_rainquail as r

K = range(4)


def reduce_rows(matrix):
    rows = [list(map(Q, row)) for row in matrix]
    if not rows:
        return [], []
    pivots = []
    for j in range(len(rows[0])):
        k = len(pivots)
        i = next((a for a in range(k, len(rows)) if rows[a][j]), None)
        if i is None:
            continue
        rows[k], rows[i] = rows[i], rows[k]
        x = rows[k][j]
        rows[k] = [v / x for v in rows[k]]
        for a, row in enumerate(rows):
            if a != k and row[j]:
                rows[a] = [v - row[j] * u for v, u in zip(row, rows[k], strict=True)]
        pivots.append(j)
        if len(pivots) == len(rows):
            break
    return rows, pivots


def obs():
    rows, _, _ = r.table()
    return [
        (log, tuple(map(sum, table)))
        for log, table in zip(r.f.logs(("VN", "VN")), rows, strict=True)
    ]


def merge(values, key):
    groups = defaultdict(list)
    for log, row in values:
        groups[key(log)].append(row)
    return {k: r.f.plus(v) for k, v in groups.items()}


def primitive(row):
    g = gcd(*row)
    return tuple(x // g for x in row)


def verified(log):
    return log[1][0][2], log[3][0][2]


def reports(log):
    return tuple(a[0] for row in log for a in row)


def trial(values):
    table = tuple(values.values())
    groups = merge([(r, r) for r in table], primitive)
    for row in table:
        total = groups[primitive(row)]
        assert all(row[j] * total[0] == total[j] * row[0] for j in K)
    rank = len(reduce_rows(list(groups))[1])
    same = [
        (i, j) for i, j in combinations(K, 2) if all(row[i] == row[j] for row in table)
    ]
    return {
        "entries": len(table),
        "directions": len(groups),
        "rank": rank,
        "paired_rank": rank**2,
        "same": same,
    }


def study():
    data = obs()
    return {
        k: trial(merge(data, key))
        for k, key in {
            "all": lambda x: x,
            "verified": verified,
            "reports": reports,
            "bag": lambda x: tuple(sorted(x)),
            "totals": lambda x: (sum(reports(x)), sum(verified(x))),
        }.items()
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
