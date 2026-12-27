"""Allocate a fixed number of calibration writes around an unknown jump."""

import json
from fractions import Fraction as Q
from itertools import product
from math import prod

S = (1, -1)
RATES = (Q(0), Q(1, 8), Q(1, 2), Q(7, 8), Q(1))


def prob(bits, x, sticky):
    if sticky and len(set(bits)) > 1:
        return Q(0)
    sample = bits[:1] if sticky else bits
    return Q(prod(3 if b == x else 1 for b in sample), 4 ** len(sample))


def masses(q, pre, post, sticky=False):
    return {
        (a, b): Q(q if a == b else 1 - q, 2)
        * prob(pre, a, sticky)
        * prob(post, b, sticky)
        for a, b in product(S, repeat=2)
    }


def feature(t):
    return tuple(
        sum(w for (a, b), w in t.items() if flag(a, b))
        for flag in (lambda a, b: a == 1, lambda a, b: b == 1, lambda a, b: a == b)
    )


def trial(q, i, j, sticky):
    correct = [0] * 3
    change = 0
    total = 0
    for bits in product(S, repeat=i + j):
        a, b = bits[:i], bits[i:]
        t = masses(q, a, b, sticky)
        z = sum(t.values())
        if not z:
            continue
        total += z
        h = feature(t)
        for k, y in enumerate(h):
            correct[k] += max(y, z - y)
        if i:
            rev = masses(q, tuple(-x for x in a), b, sticky)
            changed = h[1] * sum(rev.values()) != feature(rev)[1] * z
            change += z * int(changed)
    assert total == 1
    return {
        "q": q,
        "pre": i,
        "post": j,
        "sticky": sticky,
        "accuracy": correct,
        "change": change,
    }


def study():
    return [
        trial(q, i, n - i, s)
        for q in RATES
        for n in range(4)
        for i in range(n + 1)
        for s in (False, True)
    ]


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
