"""Identification of shared changes, exceptions and sensor errors under XOR dynamics."""

import json
from fractions import Fraction as Q
from itertools import product
from math import isqrt, prod

RATES = (Q(1, 20), Q(1, 10), Q(1, 5), Q(2, 5))


def bit(p, i):
    return p if i else 1 - p


def root(x):
    y = Q(isqrt(x.numerator), isqrt(x.denominator))
    assert y * y == x
    return y


def kernel(g, l, n=4):
    out = []
    for i in range(2**n):
        k = i.bit_count()
        out.append(
            (1 - g) * l**k * (1 - l) ** (n - k) + g * (1 - l) ** k * l ** (n - k)
        )
    check = [Q(0)] * (2**n)
    for shared, *local in product((0, 1), repeat=n + 1):
        j = sum((shared ^ z) << i for i, z in enumerate(local))
        check[j] += bit(g, shared) * prod(bit(l, z) for z in local)
    assert out == check and sum(out) == 1
    return out


def combine(a, b):
    return [sum(p * b[i ^ j] for i, p in enumerate(a)) for j in range(len(a))]


def moments(g, l, e):
    d = kernel(g, l)
    err = kernel(Q(0), 2 * e * (1 - e))
    one = combine(d, err)
    two = combine(d, one)

    def mean(x):
        return sum(p * (-1) ** (i & 1) for i, p in enumerate(x))

    m = mean(one)
    v = sum(p * (-1) ** ((i & 1) ^ ((i >> 1) & 1)) for i, p in enumerate(one))
    c = (1 - 2 * e) ** 2
    assert m == (1 - 2 * g) * (1 - 2 * l) * c and v == (1 - 2 * l) ** 2 * c * c
    assert (1 - m / root(v)) / 2 == g and (1 - root(v) / c) / 2 == l
    assert m * m / mean(two) == c
    return one, [m, v, mean(two)]


def conditional(g, l):
    d = kernel(g, l)
    p = sum(d[1::2])
    b = sum(d[3::4]) / p
    assert (b > Q(1, 2)) == (g > l) and (b == Q(1, 2)) == (g == l)
    assert p == g + l - 2 * g * l
    posterior = [
        g * (1 - l) ** i.bit_count() * l ** (4 - i.bit_count()) / v
        for i, v in enumerate(d)
    ]
    assert all(0 < x < 1 for x in posterior)
    return [p, b, min(posterior), max(posterior)]


def study():
    rows = [
        [
            g,
            l,
            *conditional(g, l),
            [moments(g, l, e)[1] for e in (Q(0), Q(1, 10), Q(1, 5))],
        ]
        for g, l in product(RATES, repeat=2)
    ]
    first = (Q(1, 10), Q(1, 20), Q(1, 5))
    second = (Q(1, 10), Q(79, 320), Q(1, 10))
    p, x = moments(*first)
    q, y = moments(*second)
    assert p == q and x[2] != y[2]
    return {"rows": rows, "example": [first, second, p, x, y]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
