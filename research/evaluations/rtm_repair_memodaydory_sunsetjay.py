"""Three equally expensive independent audits and the danger of clipping."""

import json
from fractions import Fraction as Q
from math import comb

from rtm_repair_memodaydory_brindletern import RATES, WORLD, density, encode, weight


def by_bit(equal, e):
    mean = second = Q(0)
    p = 1 - e if equal else e
    for i in range(4):
        mass = comb(3, i) * p**i * (1 - p) ** (3 - i)
        v = (Q(i, 3) - e) / (1 - 2 * e)
        mean += v * mass
        second += v * v * mass
    assert mean == int(equal)
    return second


def check(e):
    majority = 3 * e**2 - 2 * e**3

    def var(x):
        return x * (1 - x) / (1 - 2 * x) ** 2

    for equal in (False, True):
        assert by_bit(equal, e) == int(equal) + var(e) / 3
    peak = [Q(0)] * 3
    clipped = copied = Q(0)
    for h in WORLD:
        for pred in WORLD:
            dist = sum(x != y for x, y in zip(encode(h), encode(pred), strict=True))

            def spread(v, dist=dist):
                return (1 + v) ** (4 - dist) * v**dist - int(dist == 0)

            values = (spread(var(e)) / 3, spread(var(majority)), spread(var(e) / 3))
            for i, v in enumerate(values):
                peak[i] = max(peak[i], v)
            target = int(h == pred)
            wrong = trim = Q(0)
            for y in WORLD:
                p = density(h, y, e)
                wrong += p * weight(pred, y, majority)
                trim += p * min(1, max(0, weight(pred, y, e)))
            clipped = max(clipped, abs(trim - target))
            copied = max(copied, abs(wrong - target))
    return {
        "majority_error": str(majority),
        "variances": list(map(str, peak)),
        "copy_majority_bias": str(copied),
        "one_clipped_bias": str(clipped),
    }


if __name__ == "__main__":
    print(json.dumps({str(e): check(e) for e in RATES}, sort_keys=True))
