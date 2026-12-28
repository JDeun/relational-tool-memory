"""Calibration information and predictive value need not rank probes alike."""

import json
from fractions import Fraction as Q
from math import log2


def accuracy(weights, checks=()):
    groups = {}
    for i, w in enumerate(weights):
        key = tuple(i == j for j in checks)
        v = groups.setdefault(key, [0, 0])
        v[int(i == 2)] += w
    return sum(max(v) for v in groups.values())


def gains(w):
    base = accuracy(w)
    return [accuracy(w, (i,)) - base for i in range(3)]


def entropy(p):
    return -p * log2(p) - (1 - p) * log2(1 - p)


def study():
    w = [Q(1, 2), Q(3, 10), Q(1, 5)]
    count = 0
    both = 0
    for i in range(1, 19):
        for j in range(1, 20 - i):
            z = [Q(a, 20) for a in (i, j, 20 - i - j)]
            base = accuracy(z)
            g = gains(z)
            ceiling = 1 - base
            assert max(g) <= ceiling <= 1 - max(z)
            assert g[2] == ceiling and min(g) >= 0
            assert accuracy(z, (0, 1)) == 1
            count += 1
            both += int(g[0] == g[1] == 0 and ceiling > 0)
    return {
        "base": accuracy(w),
        "gain": gains(w),
        "info": [round(entropy(q), 8) for q in w],
        "two": accuracy(w, (0, 1)),
        "checks": count,
        "zero": both,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
