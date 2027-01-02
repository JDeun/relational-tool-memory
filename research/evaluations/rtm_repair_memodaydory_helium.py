"""HELIUM. Combine even and odd likelihood coefficients without latent enumeration."""

import json
from fractions import Fraction as Q
from itertools import product

SIGNS = (-1, 1)
PRIORS = (Q(1, 4), Q(1, 2), Q(3, 4))
RATES = (Q(2, 16), Q(4, 16), Q(6, 16))


def histories():
    return tuple(
        (d, x1, x2, y1, y2)
        for d in (0, 1)
        for x1, x2, y1, y2 in product(SIGNS, repeat=4)
        if not d or y1 == y2
    )


def pair(a, b):
    """(1+a*s)(1+b*s) has only constant and linear terms since s*s=1."""
    return 1 + a * b, a + b


def posterior(hist, pi, r):
    """Return joint observed mass, two conditional signs and P(A | history)."""
    d, x1, x2, y1, y2 = hist
    if d not in (0, 1) or (d and y2 != y1) or not all(k in SIGNS for k in hist[1:]):
        raise ValueError("invalid history or inconsistent copy")
    pi, r = Q(pi), Q(r)
    if not (0 <= pi <= 1 and 0 <= r <= 1):
        raise ValueError("invalid probability")
    even_x, odd_x = pair(Q(3 * x1, 4), Q(x2, 2))
    even_y, odd_y = pair((1 - 2 * r) * y1, Q((1 - d) * y2, 2))
    # E[U]=E[V]=0, E[UV]=2*pi-1. The copy has no independent likelihood.
    corr = 2 * pi - 1
    even = even_x * even_y
    odd = odd_x * odd_y
    z = even + corr * odd
    u = (odd_x * even_y + corr * even_x * odd_y) / z
    v = (even_x * odd_y + corr * odd_x * even_y) / z
    return z / (2 ** (5 - d)), u, v, pi * (even + odd) / z


def reverse(hist):
    return (hist[0], *(-x for x in hist[1:]))


def optimal(x):
    return 1 if x >= 0 else -1


def audit(pi, r):
    states = histories()
    rows = [posterior(hist, pi, r) for hist in states]
    if sum(row[0] for row in rows) != 1:
        raise ArithmeticError("mass")
    flipped = dict(zip(states, rows, strict=True))
    sign_count = strength_count = ties = 0
    sign_mass = strength_mass = gap = tie_mass = Q()
    for hist, (mass, u, v, cause) in zip(states, rows, strict=True):
        if flipped[reverse(hist)] != (mass, -u, -v, cause):
            raise ArithmeticError("polarity")
        if optimal(u) != optimal(v):
            sign_count += 1
            sign_mass += mass
        distance = abs(abs(u) - abs(v))
        if distance:
            strength_count += 1
            strength_mass += mass
        gap += mass * distance
        # A zero mean reverses exactly, but the tie rule keeps predicting +1.
        ties += (u == 0) + (v == 0)
        tie_mass += mass * ((u == 0) + (v == 0)) / 2
    return {
        "pi": pi,
        "r": r,
        "rows": rows,
        "reversal": True,
        "ties": ties,
        "tie_mass": tie_mass,
        "sign_count": sign_count,
        "sign_mass": sign_mass,
        "strength_count": strength_count,
        "strength_mass": strength_mass,
        "mean_gap": gap,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            [audit(pi, r) for pi, r in product(PRIORS, RATES)],
            sort_keys=True,
            default=str,
            allow_nan=False,
        )
    )
