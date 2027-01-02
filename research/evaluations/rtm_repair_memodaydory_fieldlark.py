"""Recover novel Boolean question meanings from stable and revised contexts."""

import json
from itertools import combinations, product
from math import prod

BITS = (0, 1)
CUBES = tuple(product(BITS, repeat=3))
OLD = tuple(t for t in CUBES if t[1] == t[2])
NEW = tuple(t for t in CUBES if t[1] != t[2])


def families(degree):
    terms = [q for d in range(degree + 1) for q in combinations(range(3), d)]
    groups = {}
    for bits in product(BITS, repeat=len(terms)):
        table = tuple(
            sum(b * prod(t[i] for i in q) for q, b in zip(terms, bits, strict=True)) % 2
            for t in OLD + NEW
        )
        groups.setdefault(table[:4], []).append(table[4:])
    return groups


def required(options):
    for n in range(5):
        for q in combinations(range(4), n):
            if len({tuple(row[i] for i in q) for row in options}) == len(options):
                return n
    raise AssertionError


def trial(degree):
    groups = families(degree)
    base = set(groups[(0, 0, 0, 0)])
    for options in groups.values():
        assert {
            tuple(a ^ b for a, b in zip(t, options[0], strict=True)) for t in options
        } == base
    return {
        "groups": len(groups),
        "count": sum(map(len, groups.values())),
        "remaining": len(base),
        "checks": sorted(set(map(required, groups.values()))),
    }


def study():
    linear = tuple(t[0] for t in OLD + NEW)
    alternate = tuple(c ^ (c * (1 - u) * b) for c, u, b in OLD + NEW)
    assert (
        linear[:4] == alternate[:4]
        and sum(x != y for x, y in zip(linear, alternate, strict=True)) == 1
    )
    assert alternate[4:] not in families(2)[alternate[:4]]
    return {
        "rows": [trial(i) for i in (1, 2, 3)],
        "exception": [linear, alternate],
        "unstable": NEW,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
