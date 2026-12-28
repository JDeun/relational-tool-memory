"""Population calibration with two channels. Copied readouts can mimic a different world."""

import json
from fractions import Fraction as Q
from itertools import combinations, product
from math import isqrt

STATES = ((1, 1), (-1, 1), (-1, -1), (1, -1))


def observed(w, a, b, copy):
    out = {}
    for i, j, k, l in product((1, -1), repeat=4):
        mass = 0
        for r, (x, y) in zip(w, STATES, strict=True):
            m = r * (1 - a if i == x else a) * (1 - b if k == y else b)
            if copy:
                mass += m * (i == j and k == l)
            else:
                mass += m * (1 - a if j == x else a) * (1 - b if l == y else b)
        out[i, j, k, l] = mass
    return out


def root(x):
    s = Q(isqrt(x.numerator), isqrt(x.denominator))
    assert s > 0 and s * s == x
    return s


def recover(o):
    a = root(sum(i * j * v for (i, j, _, _), v in o.items()))
    b = root(sum(k * l * v for (_, _, k, l), v in o.items()))
    m = sum(i * v for (i, _, _, _), v in o.items()) / a
    n = sum(k * v for (_, _, k, _), v in o.items()) / b
    h = sum(i * k * v for (i, _, k, _), v in o.items()) / (a * b)
    return tuple((1 + i * m + k * n + i * k * h) / 4 for i, k in STATES), a, b


def study():
    groups = []
    for a, b in product((Q(0), Q(1, 10), Q(1, 4)), repeat=2):
        total = failed = 0
        for i, j, k in combinations(range(11), 3):
            w = tuple(Q(x, 8) for x in (i, j - i - 1, k - j - 1, 10 - k))
            assert recover(observed(w, a, b, False)) == (w, 1 - 2 * a, 1 - 2 * b)
            same = observed(w, a, b, True)
            alt, _, _ = recover(same)
            assert same == observed(alt, Q(0), Q(0), False)
            failed += alt != w
            total += 1
        groups.append([str(a), str(b), total, failed])
    return groups


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
