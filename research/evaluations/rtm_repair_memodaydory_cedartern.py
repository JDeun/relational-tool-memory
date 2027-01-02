"""Single maintenance changes under physical interventions."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import combinations

B, D, S, W = range(4)
WORLD = tuple(range(4))
U = tuple(range(8))
PANEL = (2, 0, 3)


def signal(k, i):
    x = i >> 2
    y = (i >> 1) & 1
    e = int(i == 2)
    return (x ^ e, x, 1 ^ x ^ e, y ^ e)[k]


def split(group, i):
    return tuple(tuple(k for k in group if signal(k, i) == v) for v in (0, 1))


def distinct(t):
    return len({tuple(signal(k, i) for i in t) for k in WORLD}) == len(WORLD)


@cache
def solve(group, avg):
    if len(group) == 1:
        return Q(0), None
    options = []
    for i in U:
        a, b = split(group, i)
        if not a or not b:
            continue
        x, y = solve(a, avg)[0], solve(b, avg)[0]
        cost = (len(a) * x + len(b) * y) / len(group) if avg else max(x, y)
        options.append((1 + cost, i))
    return min(options)


def study():
    fixed = next(
        [t for t in combinations(U, k) if distinct(t)]
        for k in range(1, 9)
        if any(distinct(t) for t in combinations(U, k))
    )
    groups = {}
    for i in U:
        a, b = split(WORLD, i)
        groups.setdefault(str(min(a, b)), []).append(i)
    return {
        "fixed": fixed,
        "partitions": groups,
        "signature": [[signal(k, i) for i in PANEL] for k in WORLD],
        "depth": list(map(str, solve(WORLD, False))),
        "average": list(map(str, solve(WORLD, True))),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
