"""Exact joint-address state needed when write locations co-vary."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

TESTS = list(product(product((0, 1), repeat=3), [Q(i, 4) for i in range(5)]))
IJ = list(product((0, 1), repeat=2))


def outcomes(x, p):
    return [(1 - p) * x[2 if j == 0 else i] + p * x[2 if j else 1 - i] for i, j in IJ]


TABLE = [outcomes(*q) for q in TESTS]


def predict(m):
    return tuple(sum(a * b for a, b in zip(m, vals, strict=True)) for vals in TABLE)


def joint(u, v, c):
    return ((1 - u) * (1 - v) + c, (1 - u) * v - c, u * (1 - v) - c, u * v + c)


def states():
    for i in range(9):
        for j in range(9 - i):
            for k in range(9 - i - j):
                yield tuple(Q(x, 8) for x in (i, j, k, 8 - i - j - k))


def study():
    groups = defaultdict(set)
    distributions = set()
    signs = set()
    maximum = Q(0)
    example = None
    loss = changes = 0
    for m in states():
        u = m[2] + m[3]
        v = m[1] + m[3]
        c = m[3] - u * v
        assert joint(u, v, c) == m
        exact = predict(m)
        alt = predict(joint(u, v, 0))
        bit = tuple(z > Q(1, 2) for z in exact)
        groups[u, v].add(bit)
        signs.add(bit)
        distributions.add(exact)
        for t, (q, r) in enumerate(zip(exact, alt, strict=True)):
            if (q > Q(1, 2)) != (r > Q(1, 2)):
                changes += 1
                cost = abs(2 * q - 1)
                loss += int(cost > 0)
                if cost > maximum:
                    maximum = cost
                    example = {
                        "m": list(map(str, m)),
                        "t": t,
                        "values": TESTS[t][0],
                        "p": str(TESTS[t][1]),
                        "a": str(q),
                        "b": str(r),
                    }
    return {
        "states": [len(groups), len(signs), len(distributions)],
        "conflicts": sum(len(z) > 1 for z in groups.values()),
        "changes": changes,
        "losses": loss,
        "worst": str(maximum),
        "example": example,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
