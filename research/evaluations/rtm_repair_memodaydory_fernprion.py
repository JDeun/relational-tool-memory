"""Weighted fault mechanisms can violate the uniform activation bound."""

import json
from fractions import Fraction as Q

from rtm_repair_memodaydory_meadowowl import count


def chance(m, g, exclude):
    keys = [j for j in range(1 << m) if j.bit_count() in (2, 3)]

    def weight(k):
        return g if k & 1 else 1

    den = sum(map(weight, keys))
    assert den == count(m - 1) + g * (count(m) - count(m - 1))
    p = Q(sum(weight(k) for k in keys if not (k & (1 << exclude))), den)
    return [str(p), *[int(p * s > Q(1, 2)) for s in (Q(17, 25), Q(71, 100), Q(17, 20))]]


def study():
    return [
        [n, g, chance(n - 1, g, 0), chance(n - 1, g, 1)]
        for n in range(5, 13)
        for g in (1, 2, 4, 8, 16, 32)
    ]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
