"""Exact decision trees and randomized budgets. Scores integrate all leaves."""

import json
from fractions import Fraction as Q
from itertools import product

PRIOR = (Q(1, 2), Q(1, 4), Q(1, 4))
A = (0, 1, 2)
R = (Q(4, 5),) * 3


def fork(m, i, r):
    for bit in (0, 1):
        yield [v * (r[i] if (j == i) == bit else 1 - r[i]) for j, v in enumerate(m)]


def gain(m):
    s = sum(m)
    return [sum(max(v, s - v) for v in m) / 3, max(m)]


def risk(rule, r):
    first, left, right = rule
    if first is None:
        return (0, *gain(PRIOR))
    total = Q(1)
    vals = []
    for m, a in zip(fork(PRIOR, first, r), (left, right), strict=True):
        if a is None:
            vals.append(gain(m))
        else:
            total += sum(m)
            vals.extend(gain(q) for q in fork(m, a, r))
    return total, *map(sum, zip(*vals, strict=True))


def rules(fixed):
    yield None, None, None
    for a, b, c in product(A, (*A, None), (*A, None)):
        if not fixed or b == c:
            yield a, b, c


def frontier(r, fixed):
    pts = [risk(plan, r) for plan in rules(fixed)]

    def best(b, k):
        candidates = [v[k] for v in pts if v[0] <= b]
        for x, y in product(pts, repeat=2):
            if x[0] < b < y[0]:
                p = (b - x[0]) / (y[0] - x[0])
                candidates.append((1 - p) * x[k] + p * y[k])
        return max(candidates)

    return [[str(best(b, k)) for k in (1, 2)] for b in (0, 1, Q(3, 2), 2)]


def study():
    return {
        key: {
            "fixed": frontier(r, True),
            "branch": frontier(r, False),
            "early": list(map(str, risk((0, 1, None), r))),
            "repeat": list(map(str, risk((1, 2, 1), r))),
        }
        for key, r in [("equal", R), ("weak", (Q(7, 10), *R[1:]))]
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
