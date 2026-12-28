"""A ceiling on changes to individual Bayes decisions caused by action priors alone."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb


def count(m):
    return comb(m, 2) + comb(m, 3)


def rates(u, v, w, flip):
    p = q = Q(0)
    for a, b, f in product((0, 1), repeat=3):
        r = (
            Q(1 if a ^ u ^ v else 4, 5)
            * Q(1 if a ^ b ^ w else 4, 5)
            * Q(3 if f ^ a ^ b ^ (u & w) ^ flip else 17, 20)
        )
        p += b * r
        q += f * r
    return p, q


def study():
    data = [rates(*t) for t in product((0, 1), repeat=4)]
    out = []
    for n in range(5, 13):
        active = Q(count(n - 2), count(n - 1))
        change = [
            sum(r * active > Q(1, 2) for r in column)
            for column in zip(*data, strict=True)
        ]
        assert active == sum(
            Q(1, count(n - 1))
            for k in range(1 << (n - 1))
            if not k & 1 and k.bit_count() in (2, 3)
        )
        out.append([n, str(active), *change, active * Q(17, 20) > Q(1, 2)])
    return {"rows": out, "peaks": [str(max(t)) for t in zip(*data, strict=True)]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
