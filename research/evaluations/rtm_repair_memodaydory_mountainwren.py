"""Two probes and a shared hidden regime at one of four unknown speeds."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import prod

import rtm_repair_memodaydory_rosefinchblue as m

RATES = (0, 1, 4, 7)
TYPES = tuple(product(("E", "M"), repeat=2))
PAIRS = tuple(product(m.SIGNS, repeat=2))
SCHEDULE = ("VN", "NC")


def logs(schedule=SCHEDULE):
    orders = ("NN", schedule[0], "NN", schedule[1])

    def entries(a):
        return [(r, a, o) for r in m.SIGNS for o in m.outcomes(a)]

    return product(*[tuple(product(entries(a), entries(b))) for a, b in orders])


@cache
def emission(row, kind):
    return tuple(
        prod(
            m.weights(*e)[m.WORLDS.index((c, h))]
            for e, c in zip(row, kind, strict=True)
        )
        for h in m.SIGNS
    )


@cache
def block(log, kind, k):
    if not log:
        return 1, 1
    u, v = block(log[:-1], kind, k)
    a, b = emission(log[-1], kind)
    x, y = u * a, v * b
    return (8 - k) * x + k * y, k * x + (8 - k) * y


def brute(log, kind, k):
    rows = [0, 0]
    for path in product((0, 1), repeat=len(log) + 1):
        prob = prod(
            emission(row, kind)[path[i]] * (k if path[i] != path[i + 1] else 8 - k)
            for i, row in enumerate(log)
        )
        rows[path[-1]] += prob
    return tuple(rows)


@cache
def coeff(kind, h):
    return tuple(
        prod(2 + sign * (h if c == "E" else 1) for sign, c in zip(p, kind, strict=True))
        for p in PAIRS
    )


def plus(seq):
    return tuple(map(sum, zip(*seq, strict=True)))


def masses(log, k):
    return plus(
        [
            tuple(y * z for z in coeff(kind, h))
            for kind in TYPES
            for h, y in zip(m.SIGNS, block(log, kind, k), strict=True)
        ]
    )


def mix(log):
    return plus([masses(log, k) for k in RATES])


def decisions(row):
    a, b, c, d = row
    x = 1 if a + b >= c + d else -1
    y = 1 if a + c >= b + d else -1
    return (x, y), PAIRS[max(range(4), key=row.__getitem__)]


def score(row, pred):
    (x, y), pair = pred
    a, b, c, d = row
    one = (a + b if x == 1 else c + d) + (a + c if y == 1 else b + d)
    return one, row[PAIRS.index((x, y))], row[PAIRS.index(pair)], sum(row)


def fractions(t):
    a, b, c, z = t
    return Q(a, 2 * z), Q(b, z), Q(c, z)


def optimal(rows):
    return fractions(plus([score(row, decisions(row)) for row in rows]))


def study():
    groups = defaultdict(list)
    checks = 0
    for log in logs():
        for kind in TYPES:
            for k in RATES:
                assert block(log, kind, k) == brute(log, kind, k)
                checks += 1
        row = mix(log)
        swap = mix(tuple((b, a) for a, b in log))
        assert swap == (row[0], row[2], row[1], row[3])
        assert decisions(row)[0][::-1] == decisions(swap)[0]
        groups[tuple(sorted(log))].append((log, row))
    allrows = [r for t in groups.values() for _, r in t]
    assert sum(map(sum, allrows)) == 32 * 16 * 32768**4
    examples = []
    for items in groups.values():
        if len({decisions(r)[0] for _, r in items}) > 1:
            examples.append([(s, decisions(r)[0]) for s, r in items])
    return {
        "logs": len(allrows),
        "groups": len(groups),
        "conflicts": len(examples),
        "checks": checks,
        "witness": examples[:1],
        "order": optimal(allrows),
        "bag": optimal([plus([r for _, r in t]) for t in groups.values()]),
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
