"""When signed totals cannot stand in for a history of interventions."""

import json
from collections import defaultdict
from functools import cache
from itertools import product

import rtm_repair_memodaydory_tuftedjay as t


def code(path):
    return tuple(path.count(i) for i in range(4))


def reduce(c):
    return sum(c), c[1] - c[0], c[3] - c[2]


@cache
def full(k, c):
    p = t.start(k)
    for j, count in enumerate(c):
        for _ in range(count):
            p = t.step(p, j // 2, j % 2)
    return p


def fix(c, j):
    return tuple(x + int(i == j ^ 1) - int(i == j) for i, x in enumerate(c))


def states(n):
    groups = defaultdict(list)
    for path in product(range(4), repeat=n):
        c = code(path)
        for j in set(path):
            m = path.index(j)
            f = fix(c, j)
            assert (
                f == code(path[:m] + (j ^ 1,) + path[m + 1 :])
                and fix(f, j ^ 1) == c
                and fix(fix(f, j ^ 1), j) == f
            )
        if c not in groups[reduce(c)]:
            groups[reduce(c)].append(c)
    return groups


@cache
def read(k, c):
    p = full(k, c)
    return tuple(x / sum(p) for x in p), t.choose(p), t.plan(p, 6 - sum(c))[1]


def study():
    rows = []
    first = {}
    for n in range(7):
        groups = states(n)
        for k in range(3):
            conflict = [0, 0, 0]
            for key, choices in groups.items():
                for j, name in enumerate(("posterior", "answer", "action")):
                    unique = {read(k, c)[j]: c for c in choices}
                    if len(unique) > 1:
                        assert k == 2
                        conflict[j] += 1
                        pair = list(unique.values())[:2]
                        first.setdefault(
                            name,
                            {
                                "state": key,
                                "counts": pair,
                                "outputs": [read(k, c)[j] for c in pair],
                            },
                        )
            rows.append(
                {"n": n, "world": k, "states": len(groups), "conflict": conflict}
            )
    return {"rows": rows, "examples": first}


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
