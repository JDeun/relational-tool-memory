"""A nonlinear scalar gate can leave the rank-one class."""

import json
from fractions import Fraction as Q
from itertools import product


def gain(x):
    n = sum(t * t for t in x)
    return n / (1 + n)


def det(x):
    return x[0][0] * x[1][1] - x[1][0] * x[0][1]


def study():
    p = [Q(0), Q(1)]
    q = [Q(-1), Q(1)]
    x = [[1 - gain(q), gain(q) - gain(p)], [1, 0]]
    assert det(x) != 0
    count = 0
    for s, t, a, b, k, v in product((Q(-1), Q(0), Q(1)), repeat=6):
        if not a and not b:
            continue
        # Previous difference (s,t) outer (a,b), key (1,k), residual (1,v).
        c = s + k * t
        e = [1 - a * c, v - b * c]
        parallel = (e[0] * a + e[1] * b) / (a * a + b * b)
        delta = -c / 2 + (gain(e) - Q(1, 2)) * parallel
        y = [
            [
                s * z + Q(1, 2) * (r - l) + (gain(e) - Q(1, 2)) * parallel * z
                for z, r, l in zip((a, b), e, (1, v), strict=True)
            ],
            [
                t * z + k * (Q(1, 2) * (r - l) + (gain(e) - Q(1, 2)) * parallel * z)
                for z, r, l in zip((a, b), e, (1, v), strict=True)
            ],
        ]
        assert (
            y
            == [
                [(s + delta) * a, (s + delta) * b],
                [(t + k * delta) * a, (t + k * delta) * b],
            ]
            and det(y) == 0
        )
        count += 1
    return [str(det(x)), count]


if __name__ == "__main__":
    print(json.dumps(study()))
