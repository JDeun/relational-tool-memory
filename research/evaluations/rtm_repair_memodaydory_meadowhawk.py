"""Clarify an unknown symbol when the responder can invert their labels."""

import json
from fractions import Fraction as Q
from functools import cache

import rtm_repair_memodaydory_jacamartree as j

FIRM = (7, 1)
MIX = (7, 1, 5, 3)
ZERO = (0,) * 10
ROWS = tuple(r + (0,) for r in j.TABLES)
CHECK = 4


def add(state, k, b, d=1):
    a = list(state)
    a[2 * k + b] += d
    assert min(a) >= 0
    return tuple(a)


@cache
def like(state, rates):
    n = sum(state)
    values = []
    for row, w in zip(ROWS, j.PR[0], strict=True):
        hits = sum(state[2 * i + b] for i, b in enumerate(row))
        values.append(w * sum(p**hits * (8 - p) ** (n - hits) for p in rates))
    return tuple(values)


@cache
def decide(state, rates):
    v = like(state, rates)
    z = sum(v)
    yes = tuple(sum(w for w, r in zip(v, ROWS, strict=True) if r[i]) for i in j.IDS)
    if not any(state[8:]) and sorted(rates) == sorted(8 - a for a in rates):
        assert all(2 * a == z for a in yes)
    acts = tuple(int(2 * a > z) if min(a, z - a) * 4 < z else None for a in yes)
    err = sum(min(a, z - a) for a in yes if min(a, z - a) * 4 < z)
    return acts, (16 * err, 4 * acts.count(None) * z, 0, 0)


def join(left, right, k, den):
    a, b, c, d = tuple(x + y for x, y in zip(left, right, strict=True))
    return a, b, c + den, d + den * int(k == CHECK)


def cost(v, paid):
    return v[0] + v[1] + paid * v[2]


@cache
def plan(state, n, rates, paid, allow):
    z = sum(like(state, rates)) * 8**n
    stop = tuple(a * 8**n for a in decide(state, rates)[1])
    best = cost(stop, paid), -1, stop
    if n:
        for k in range(4 + allow):
            a, b = (
                plan(add(state, k, s), n - 1, rates, paid, allow)[2] for s in (0, 1)
            )
            v = join(a, b, k, z)
            best = min(best, (cost(v, paid), k, v))
    return best


def summary(v, rates, n, paid):
    z = sum(j.PR[0]) * len(rates) * 8**n
    return {
        "loss": Q(cost(v, paid), 64 * z),
        "error": Q(v[0], 64 * z),
        "abstain": Q(v[1], 16 * z),
        "checks": Q(v[3], z),
        "asks": Q(v[2] - v[3], z),
    }


def trial(n, rates, paid):
    a = plan(ZERO, n, rates, paid, False)
    b = plan(ZERO, n, rates, paid, True)
    assert b[0] <= a[0] and summary(a[2], rates, n, paid)["loss"] == Q(1, 4)
    return dict(
        n=n, rates=rates, paid=paid, first=b[1], **summary(b[2], rates, n, paid)
    )


def study():
    assert all(j.PR[0][k] == j.PR[0][15 - k] for k in range(16))
    return [trial(n, r, p) for r in (FIRM, MIX) for p in (0, 1) for n in range(7)]


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
