"""CRANESBILL. Identify a symmetric eight-class channel from equalities alone."""

import json
from fractions import Fraction as Q
from itertools import product
from math import isqrt


def channel(p, i):
    return p if i == 0 else (1 - p) / 7


def statistics(p, d):
    s2 = p**2 + (1 - p) ** 2 / 7
    s3 = p**3 + (1 - p) ** 3 / 49
    return d + (1 - d) * s3, 3 * (1 - d) * (s2 - s3), (1 - d) * (1 - 3 * s2 + 2 * s3)


def positive_root(x):
    m, n = isqrt(x.numerator), isqrt(x.denominator)
    assert m * m == x.numerator and n * n == x.denominator
    return Q(m, n)


def recover(b, c):
    t = 2 * b / 3 + c
    if t == 0:
        return None
    h = b / (3 * t)
    k = 5 + 56 * h
    p = (k + positive_root(k * k - 192 * (6 - 42 * h))) / 96
    return p, 1 - t / (1 - p * p - (1 - p) ** 2 / 7)


def distribution(p, d):
    prob = [channel(p, i) for i in range(8)]

    def weight(x, y, z):
        return (
            sum(
                (1 - d) * prob[r ^ x] * prob[r ^ y] * prob[r ^ z]
                + d * prob[r ^ x] * (x == y == z)
                for r in range(8)
            )
            / 8
        )

    return [weight(*row) for row in product(range(8), repeat=3)]


def study():
    seen = set()
    zero = 0
    for i, j in product(range(4, 33), range(33)):
        p, d = Q(i, 32), Q(j, 32)
        a, b, c = statistics(p, d)
        assert sum((a, b, c)) == 1
        answer = recover(b, c)
        if p == 1 or d == 1:
            assert answer is None
            zero += 1
        else:
            assert answer == (p, d)
            seen.add((b, c))
    cases = [((Q(0), Q(13, 1728)), (Q(13, 48), Q(0))), ((Q(1), Q(0)), (Q(5, 8), Q(1)))]
    out = []
    for a, b in cases:
        left, right = distribution(*a), distribution(*b)
        assert sum(left) == sum(right) == 1
        out.append(
            {
                "a": a,
                "b": b,
                "frequency": statistics(*a),
                "total": len(left),
                "identical": left == right,
            }
        )
    return {"identified": len(seen), "singular": zero, "cases": out}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
