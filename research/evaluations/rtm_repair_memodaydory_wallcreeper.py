"""WALLCREEPER. Recover a shared unsigned direction from two cross moments."""

import json
from fractions import Fraction as Q
from itertools import product

A = Q(5, 4)
D = Q(7, 4)
RHO = Q(9, 16)
SIGNS = (-1, 1)
CAUSES = (1, -1, 0)
COORDINATE = tuple(tuple(Q(i == j) for i in range(3)) for j in range(3))
ROTATED = tuple(tuple(x - Q(2, 3) for x in row) for row in COORDINATE)
PRIORS = {
    "both": (Q(1, 2), Q(1, 4), Q(1, 4)),
    # Move the absent branch's mass to C=0, leaving the other branch unchanged.
    "plus_only": (Q(1, 2), Q(0), Q(1, 2)),
    "minus_only": (Q(0), Q(1, 4), Q(3, 4)),
}


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def apply(matrix, vector):
    return tuple(dot(row, vector) for row in matrix)


def outer(x, y):
    return tuple(tuple(a * b for b in y) for a in x)


def combine(left, right, x=1, y=1):
    return tuple(
        tuple(x * a + y * b for a, b in zip(row, col, strict=True))
        for row, col in zip(left, right, strict=True)
    )


def swap_matrix(x, y):
    return combine(outer(x, y), outer(y, x))


def square(matrix):
    columns = tuple(zip(*matrix, strict=True))
    return tuple(tuple(dot(row, col) for col in columns) for row in matrix)


def command(u, branch, own, other, o, c):
    return tuple(
        A * own * x + D * o * c * other * y for x, y in zip(u, branch, strict=True)
    )


def moments(basis, prior):
    """Cross noise terms vanish by independent zero-mean noise on the two commands."""
    u, v, w = basis
    first = second = outer((Q(0),) * 3, u)
    mass = Q(0)
    for c, pc in zip(CAUSES, prior, strict=True):
        branch = w if c == -1 else v
        for o, b0, b1, j in product(SIGNS, repeat=4):
            probability = pc * (1 + j * RHO * c) / 16
            mass += probability
            x0 = command(u, branch, b0, b1, o, c)
            x1 = command(u, branch, b1, b0, o, c)
            cross = outer(x0, x1)
            first = combine(first, cross, 1, probability * o)
            second = combine(second, cross, 1, probability * o * j / RHO)
    assert mass == 1
    assert all(m == tuple(zip(*m, strict=True)) for m in (first, second))
    return first, second


def separate(first, second, sign, p):
    numerator = combine(second, first, 1, sign)
    if p == 0:
        assert all(not any(row) for row in numerator)
        return None
    scale = 2 * A * D * p
    return tuple(tuple(x / scale for x in row) for row in numerator)


def spectrum(matrix, basis):
    """Certify a complete rational eigenbasis, including the top multiplicity."""
    assert tuple(apply(basis, x) for x in basis) == COORDINATE
    values = []
    for axis in basis:
        transformed = apply(matrix, axis)
        value = dot(axis, transformed)
        assert transformed == tuple(value * x for x in axis)
        values.append(value)
    return values, values.count(max(values))


def compare(basis, prior):
    u, v, w = basis
    first, second = moments(basis, prior)
    plus = separate(first, second, 1, prior[0])
    minus = separate(first, second, -1, prior[1])
    assert plus == (swap_matrix(u, v) if prior[0] else None)
    assert minus == (swap_matrix(u, w) if prior[1] else None)
    available = [square(m) for m in (plus, minus) if m is not None]
    squares = combine(*available) if len(available) == 2 else available[0]
    values, multiplicity = spectrum(squares, basis)
    assert values == [len(available), int(bool(prior[0])), int(bool(prior[1]))]
    # Exchange u with the retained auxiliary direction. When only one relation
    # survives this leaves both moments identical, not just their square sum.
    exchanged = (v, u, w) if plus is not None else (w, v, u)
    ambiguous = moments(exchanged, prior) == (first, second)
    assert ambiguous == (multiplicity == 2)
    return {
        "prior": prior,
        "M1": first,
        "M2": second,
        "plus": plus,
        "minus": minus,
        "squares": squares,
        "eigenvalues_uvw": values,
        "top_dimension": multiplicity,
        "unique_line": multiplicity == 1,
        "swap_preserves_moments": ambiguous,
    }


def study():
    return {
        "rows": {
            name: {
                "basis": basis,
                **{key: compare(basis, prior) for key, prior in PRIORS.items()},
            }
            for name, basis in (("coordinate", COORDINATE), ("rotated", ROTATED))
        }
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
