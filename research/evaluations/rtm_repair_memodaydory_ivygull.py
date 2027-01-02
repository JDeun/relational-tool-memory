"""Reachable posteriors under asymmetric emissions and a symmetric switching rate."""

import json
from fractions import Fraction as Q
from itertools import product


def transition(x, r):
    return (r + (1 - r) * x) / (1 - r + r * x)


def bounds(a, b):
    assert 0 < a and 0 < b and a + b < 1
    return (1 - b) / a, (1 - a) / b


def cutoff(a, b):
    return max(b * (1 - a) / (1 - a + b), a * (1 - b) / (1 - b + a))


def safe(a, b, r):
    u, v = bounds(a, b)
    return transition(u * v, r) <= min(u, v)


def certificate(a, b, r):
    u, v = bounds(a, b)
    if safe(a, b, r):
        return None
    m, n = (u, v) if u >= v else (v, u)
    s = Q(1)
    count = 0
    while transition(s, r) <= n:
        s = m * transition(s, r)
        count += 1
    return [int(u >= v), count, str(transition(s, r) / n)]


def study():
    rows = []
    h = Q(1, 1000)
    for i, j in product(range(1, 9), repeat=2):
        a, b = Q(i, 20), Q(j, 20)
        r = cutoff(a, b)
        for p in (r - h, r, r + h):
            assert safe(a, b, p) == (p >= r)
            u, v = bounds(a, b)
            assert safe(a, b, p) == (
                u * transition(u * v, p) <= u * v and v * transition(u * v, p) <= u * v
            )
        rows.append([str(a), str(b), str(r), certificate(a, b, r - h)])
    return rows


if __name__ == "__main__":
    print(json.dumps(study()))
