"""Check edits and every arrival order by ordered homogeneous products."""

import json
from fractions import Fraction as Q
from itertools import permutations, product

import rtm_repair_memodaydory_peachibis as p


def mat(y, h):
    return [
        [v * ((1 - h) * (i == j) + h * p.HALF) for j in range(2)]
        for i, v in enumerate(y)
    ]


def multiply(a, b):
    return [
        [sum(s * t for s, t in zip(x, y, strict=True)) for y in zip(*b, strict=True)]
        for x in a
    ]


def replay(ledger, h):
    ref = p.P
    m = ((1, 0), (0, 1))
    for y in ledger:
        ref = p.step(ref, y, h)
        m = multiply(mat(y, h), m)
    assert p.norm(tuple(sum(row) for row in m)) == ref
    return ref


def study():
    a = Q(3, 4), Q(1, 4)
    b = Q(1, 3), Q(2, 3)
    c = Q(2, 5), Q(3, 5)
    samples = [
        str(replay(data, p.HALF)[0]) for data in ([a, b], [a[::-1], b], [(1, 1), b])
    ]
    first = [a, b, c]
    joint = [p.pair(x, x[::-1]) for x in first]
    checked = 0
    for hazard, order in product((0, p.HALF, 1), permutations(range(3))):
        ledger = first.copy()
        goal = replay(joint, hazard)
        for i in order:
            ledger[i] = joint[i]
            once = replay(ledger, hazard)
            ledger[i] = joint[i]
            assert once == replay(ledger, hazard)
            checked += 1
        assert goal == replay(ledger, hazard)
    return samples, checked


if __name__ == "__main__":
    print(json.dumps(study()))
