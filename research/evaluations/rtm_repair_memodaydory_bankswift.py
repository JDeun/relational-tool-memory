"""Exact external schedules. Time placements can matter even with identical durations."""

import json
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_ivygull as base

A, B = base.bounds(Q(1, 10), Q(1, 5))


def safe(times):
    high, inv = A, B
    for r in times:
        high = A * base.transition(high, Q(r, 10))
        inv = B * base.transition(inv, Q(r, 10))
    return high <= A * B and inv <= A * B


def state(x, times):
    a, b = (1, 8) if x[0] else (9, 2)
    for v, r in zip(x[1:], times, strict=True):
        a, b = (
            ((10 - r) * a + r * b) * (1 if v else 9),
            ((10 - r) * b + r * a) * (8 if v else 2),
        )
    return a, b


def trial(n):
    seen = {}
    example = None
    usable = bad = ties = 0
    for times in product((1, 2), repeat=n - 1):
        ok = True
        for x in product((0, 1), repeat=n):
            a, b = state(x, times)
            ties += int(a == b)
            if a == b:
                continue
            if (a < b) != x[-1]:
                ok = False
                bad += 1
            key = x, sum(times)
            if key in seen and seen[key][0] != (a < b) and example is None:
                example = [x, seen[key][1], [times, str(Q(b, a))]]
            seen[key] = (a < b), [times, str(Q(b, a))]
        assert ok == safe(times)
        usable += int(ok)
    return {"safe": usable, "overturned": bad, "ties": ties, "example": example}


def study():
    return [trial(n) for n in range(1, 9)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
