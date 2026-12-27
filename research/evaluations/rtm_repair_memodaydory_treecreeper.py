"""TREECREEPER. One-bit encoding and arbitrary relation repair."""

import json
from fractions import Fraction as F
from itertools import product
from math import comb


def optimum(n, d):
    # Best of two reproduction words at distance d; the common coordinates match half on average.
    return F(1, 2) + F(
        sum(comb(d, k) * abs(2 * k - d) for k in range(d + 1)), 2 * n * 2**d
    )


def path(r):
    z = 6 ^ r
    for mul, offset, code in ((3, 1, 2), (5, 4, 1), (7, 3, 4)):
        z = ((mul * z + offset) % 8) ^ code
    return z


def pack(bits):
    return sum(x << r for r, x in enumerate(bits))


def study():
    n = 8
    rate = [optimum(n, d) for d in range(n + 1)]
    table = tuple(map(path, range(n)))
    assert len(set(table)) == 8
    hit = 0
    values = set()
    prob = [F(i, 36) for i in range(1, 9)]
    for y in product((0, 1), repeat=n):
        responses = tuple(y[table[i]] for i in range(n))
        byte = pack(responses)
        values.add(byte)
        assert all((byte >> i) & 1 == y[path(i)] for i in range(n))
        assert sum(a * ((byte >> i) & 1) for i, a in enumerate(prob)) == sum(
            p * y[path(r)] for r, p in enumerate(prob)
        )
        hit += max(sum(y), n - sum(y))
    return {
        "accuracy": rate,
        "majority": F(hit, n * 2**n),
        "states": len(values),
        "bits": (len(values) - 1).bit_length(),
        "path": table,
        "choices": 2**n * n,
        "prior_replays": 2**n,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
