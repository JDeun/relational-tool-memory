"""Discover a residual bit pattern using polarity-controlled observations."""

import json
from fractions import Fraction as Q
from itertools import product
from math import prod

H = range(8)
DEN = 8**4


def count(x, h):
    d = (x ^ h).bit_count()
    return 7 ** (4 - d) + 7**d


def weight(s, h):
    return prod(count(x, h) for x in s)


def choose(s):
    return max(H, key=lambda h: weight(s, h))


def vote(s):
    return sum(b for b in (1, 2, 4) if sum(bool(b & j) for j in s) * 2 > len(s))


def distribution(rule=choose):
    mat = [[0] * 8 for _ in H]
    for s in product(H, repeat=3):
        a = rule(s)
        for h in H:
            mat[h][a] += weight(s, h)
    assert all(sum(r) == DEN**3 for r in mat)
    return [[Q(v, DEN**3) for v in r] for r in mat]


def study():
    out = {}
    for name, rule in [("model", choose), ("vote", vote)]:
        d = distribution(rule)
        out[name] = {
            "null": str(1 - d[0][0]),
            "hit": str(sum(d[i][i] for i in H) / 8),
            "matrix": [list(map(str, r)) for r in d],
        }
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
