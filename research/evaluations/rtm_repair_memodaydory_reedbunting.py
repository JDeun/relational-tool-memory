"""Exact evidence for a shared uniform rate over two pairs of requests."""

import json
from fractions import Fraction as Q
from itertools import product

T = Q(3, 4)
D = Q(12, 25), Q(7, 16)


def flat(bits):
    coeff = [Q(1)]
    for i, bit in enumerate(bits):
        t = T if i % 2 else Q(1)
        out = [Q(0)] * (len(coeff) + 1)
        for j, v in enumerate(coeff):
            out[j] += v * (1 - bit)
            out[j + 1] += v * t * (2 * bit - 1)
        coeff = out
    return sum(v / (k + 1) for k, v in enumerate(coeff))


def study():
    x = list(product((0, 1), repeat=2))
    joint = [[flat(i + j) for j in x] for i in x]
    assert all(sum(row) == flat(i) for row, i in zip(joint, x, strict=True))
    assert sum(map(sum, joint)) == 1
    a = flat((1, 1))
    rate = sum(joint[-1][1::2]) / a
    assert rate == Q(9, 16)
    w = [v / (v + D[0] * D[1]) for v in (a, T / 4)]
    return {
        "joint": joint,
        "weights": w,
        "next": [v * rate + (1 - v) * D[1] for v in w],
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
