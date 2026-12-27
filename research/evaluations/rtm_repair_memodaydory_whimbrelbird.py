"""Equal report counts can conceal a reversal."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_rosefinchblue as m

PRIORS = {"E": (1, 1, 0, 0), "M": (0, 0, 1, 1), "both": m.START}


def signal(s, name):
    a, b, c, d = s
    return {
        "write": 2 * (a - b + c + d),
        "report": a - b + c - d,
        "cause": 4 * (a + b - c - d),
        "sensor": 2 * (a + b + c - d),
    }[name]


def trial(n, prior, kind):
    groups = defaultdict(list)
    z = 0
    for row in product(m.SIGNS, repeat=n):
        s = m.follow(row, PRIORS[prior])
        z += sum(s)
        groups[row.count(1)].append((row, signal(s, kind), sum(s)))
    assert z == sum(PRIORS[prior]) * 512**n
    before = after = 0
    example = None
    conflicts = 0
    for g in groups.values():
        before += abs(sum(x[1] for x in g))
        after += sum(abs(x[1]) for x in g)
        low = min(g, key=lambda x: x[1])
        high = max(g, key=lambda x: x[1])
        if low[1] < 0 < high[1]:
            conflicts += 1
            if example is None:
                example = [(u, Q(d, 4 * v)) for u, d, v in (low, high)]
    assert before <= after
    return {
        "n": n,
        "count": Q(1, 2) + Q(before, 8 * z),
        "order": Q(1, 2) + Q(after, 8 * z),
        "conflicts": conflicts,
        "witness": example,
    }


def study():
    return {
        p: {k: [trial(n, p, k) for n in range(1, 13)] for k in ("write", "report")}
        for p in PRIORS
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
