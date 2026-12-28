"""Updating at notification time is generally different from amending a device."""

import json
from fractions import Fraction as Q

HALF = Q(1, 2)
P = (HALF, HALF)


def norm(x):
    return tuple(t / sum(x) for t in x)


def pair(a, b):
    return tuple(u * v for u, v in zip(a, b, strict=True))


def step(p, y, h):
    return norm(pair(tuple((1 - h) * v + h * HALF for v in p), y))


def experiment(h, delay):
    x = Q(4, 5), Q(1, 5)
    y = x[::-1]
    ref = step(P, pair(x, y), h)
    pending = step(P, x, h)
    for _ in range(delay):
        ref = step(ref, (1, 1), h)
        pending = step(pending, (1, 1), h)
    return [str(ref[0]), str(norm(pair(pending, y))[0])]


def study():
    return [experiment(h, n) for h, n in ((HALF, 1), (0, 1), (HALF, 0))]


if __name__ == "__main__":
    print(json.dumps(study()))
