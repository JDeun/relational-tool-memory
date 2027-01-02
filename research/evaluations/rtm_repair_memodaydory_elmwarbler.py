"""A posterior decision may ignore a pre-disclosure command prior."""

import json
from fractions import Fraction as Q
from itertools import product


def value(p, plan):
    s = Q(1, 8)
    for g, q in product(range(2), repeat=2):
        j = plan[2 * g + q]
        r = Q(1) if g == j else Q(1, 2)
        s += Q(3, 8) * (p if q else 1 - p) * (1 + r * (j == q)) / 2
    return s


def solve(p, early):
    policies = [
        a
        for a in product(range(2), repeat=4)
        if early or (a[0] == a[1] and a[2] == a[3])
    ]
    best = max(policies, key=lambda z: value(p, z))
    choice = []
    for g in range(2):
        if early:
            choice.extend((0, 1))
        else:
            choice.extend([int(p * (1 + (g == 1)) > (1 - p) * (1 + (g == 0)))] * 2)
    assert value(p, best) == value(p, choice)
    return choice


def study():
    rows = []
    for i in range(1, 12):
        p = Q(i, 12)
        a = solve(p, True)
        b = solve(p, False)
        assert a == [0, 1, 0, 1]
        rows.append(
            [p, a, b, value(p, a), value(p, b), value(p, solve(Q(1, 2), False))]
        )
    return rows


if __name__ == "__main__":
    print(json.dumps(study(), default=str))
