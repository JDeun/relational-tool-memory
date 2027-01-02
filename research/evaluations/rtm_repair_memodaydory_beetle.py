"""BEETLE. An exact two-factor realization of a switching posterior."""

import json
from fractions import Fraction as Q
from itertools import product


def compose(l, r):
    a, b, c, d = l
    u, v, w, z = r
    return (a * u + b * w, a * v + b * z, c * u + d * w, c * v + d * z)


def det(t):
    a, b, c, d = t
    return a * d - b * c


def matrices(b, h):
    if abs(b) >= 1 or not 0 <= h <= Q(1, 2):
        raise ValueError("outside the limiting two-factor family")
    # Each matrix has the form I-beta*unit(k)*unit(k)^T, with
    # k=(1,-sign(b)), then k=(0,1). Zero key represents the identity.
    g = abs(b) / (1 + abs(b))
    x = b / (1 + abs(b))
    return (1 - g, x, x, 1 - g), (1, 0, 0, 1 - 2 * h)


def target(b, h):
    return 1, b, (1 - 2 * h) * b, 1 - 2 * h


def audit():
    checks = wrong_order = asymmetric = singular = negative = 0
    for b, h in product(
        (Q(i, 16) for i in range(-15, 16)), (Q(i, 32) for i in range(33))
    ):
        t = target(b, h)
        if det(t) != (1 - b * b) * (1 - 2 * h):
            raise ArithmeticError("determinant")
        if h > Q(1, 2):
            negative += det(t) < 0
            continue
        first, second = matrices(b, h)
        got = tuple((1 + abs(b)) * x for x in compose(second, first))
        if got != t:
            raise ArithmeticError("coefficient mismatch")
        wrong_order += compose(second, first) != compose(first, second)
        singular += det(got) == 0
        asymmetric += got[1] != got[2]
        checks += 1
    return {
        "including_boundary": checks,
        "reversed_order_mismatch": wrong_order,
        "not_one_symmetric_factor": asymmetric,
        "zero_determinant": singular,
        "negative_determinant": negative,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True))
