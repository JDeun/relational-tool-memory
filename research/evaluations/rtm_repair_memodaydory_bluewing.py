"""BLUEWING. Resolve a tied pair of axes with independent calibration reports."""

import json
from fractions import Fraction as Q
from itertools import product

A, D, RHO = Q(5, 4), Q(7, 4), Q(9, 16)
PRIOR = {1: Q(15, 49), -1: Q(10, 49), 0: Q(24, 49)}
SIGNS = (-1, 1)
INDEX = range(3)
IDENTITY = tuple(tuple(Q(i == j) for j in INDEX) for i in INDEX)
ZERO = tuple((Q(0),) * 3 for _ in INDEX)


def outer(x, y):
    return tuple(tuple(a * b for b in y) for a in x)


def add(left, right, factor=1):
    return tuple(tuple(left[i][j] + factor * right[i][j] for j in INDEX) for i in INDEX)


def square(m):
    return tuple(
        tuple(sum(m[i][k] * m[k][j] for k in INDEX) for j in INDEX) for i in INDEX
    )


def reports(c, first, second, copied):
    p = (1 + first * RHO * c) / 2
    return p * (int(second == first) if copied else (1 + second * RHO * c) / 2)


def moments(copied):
    # Coordinates are u, v=w, and an unused orthogonal direction.
    s = h = plus = minus = ZERO
    total = Q(0)
    for c, o, b0, b1, j1, j2 in product(PRIOR, SIGNS, SIGNS, SIGNS, SIGNS, SIGNS):
        probability = PRIOR[c] * reports(c, j1, j2, copied) / 8
        total += probability
        x = (A * b0, D * o * c * b1, Q(0))
        y = (A * b1, D * o * c * b0, Q(0))
        # The independent additive noises contribute I to the raw second
        # moment and zero to the cross moment. Integrate them analytically.
        centered = outer(x, x)
        cross = outer(x, y)
        s = add(s, centered, probability / A**2)
        h = add(h, centered, probability * (1 - j1 * j2 / RHO**2) / A**2)
        scale = probability * o / (2 * A * D)
        plus = add(plus, cross, scale * (j1 / RHO + 1))
        minus = add(minus, cross, scale * (j1 / RHO - 1))
    assert total == 1
    return s, h, plus, minus


def spectrum(m):
    assert all(m[i][j] == 0 for i in INDEX for j in INDEX if i != j)
    values = tuple(m[i][i] for i in INDEX)
    ordered = sorted(values, reverse=True)
    return {
        "eigenvalues": values,
        "gap": ordered[0] - ordered[1],
        "top_dimension": values.count(ordered[0]),
        "unique_u": values[0] > max(values[1:]),
    }


def compare(copied):
    s, h, plus, minus = moments(copied)
    u, v, _ = IDENTITY
    swap = add(outer(u, v), outer(v, u))
    assert plus == add(ZERO, swap, PRIOR[1])
    assert minus == add(ZERO, swap, PRIOR[-1])
    assert s == add(outer(u, u), outer(v, v))
    target = add(ZERO, outer(u, u), PRIOR[0])
    assert h == (add(ZERO, s, 1 - 1 / RHO**2) if copied else target)
    weighted = add(square(plus), square(minus))
    with_s = add(weighted, square(add(s, IDENTITY, -1)), -2)
    final = add(with_s, h)
    spectra = {
        "weighted": spectrum(weighted),
        "with_s": spectrum(with_s),
        "h_only": spectrum(h),
        "final": spectrum(final),
    }
    assert spectra["with_s"]["top_dimension"] == 2
    assert spectra["final"]["unique_u"] == (not copied)
    return {
        "S": s,
        "H": h,
        "T_plus": plus,
        "T_minus": minus,
        "H_matches": h == target,
        "spectra": spectra,
    }


def study():
    assert PRIOR[1] + PRIOR[-1] == A**2 / D**2
    return {
        "prior": PRIOR,
        "axes": ["u", "v=w", "orthogonal"],
        "independent": compare(False),
        "copied": compare(True),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
