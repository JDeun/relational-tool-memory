"""Adaptive and nonadaptive minimum complexity of distinguishing observable states."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import combinations

import rtm_repair_memodaydory_palelark as p


def solve(n):
    actions = range(n)
    groups = p.partition(actions)
    cols = [tuple(p.read(g[0], a) for g in groups) for a in actions]
    w = [len(g) for g in groups]

    def split(ids, a):
        t = {}
        for i in ids:
            t.setdefault(cols[a][i], []).append(i)
        return tuple(tuple(j) for j in t.values())

    @cache
    def search(ids):
        if len(ids) == 1:
            return (0, 0)
        opts = []
        for a in range(1, n):
            sub = split(ids, a)
            if len(sub) == 1:
                continue
            choices = [search(s) for s in sub]
            opts.append(
                (
                    1 + max(c[0] for c in choices),
                    sum(w[j] for j in ids) + sum(c[1] for c in choices),
                )
            )
        return min(d for d, _ in opts), min(v for _, v in opts)

    root = tuple(range(len(groups)))
    first = [search(g) for g in split(root, 0)]
    depth = max(d for d, _ in first)
    average = Q(sum(v for _, v in first), sum(w))
    for k in range(depth, n):
        for tests in combinations(range(1, n), k):
            if len({tuple(cols[a][i] for a in (0, *tests)) for i in root}) == len(
                groups
            ):
                return {
                    "states": len(groups),
                    "depth": depth,
                    "average": str(average),
                    "fixed": tests,
                }
    raise AssertionError


if __name__ == "__main__":
    print(json.dumps([solve(n) for n in (8, 16)], sort_keys=True))
