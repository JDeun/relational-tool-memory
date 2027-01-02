"""LIMPKIN. Exact common-axis gap and loss of uniqueness under perturbation."""

import json
from fractions import Fraction as Q
from itertools import combinations
from math import isqrt

D = range(3)
COSINES = (Q(0), Q(3, 5), Q(-3, 5), Q(4, 5), Q(-4, 5), Q(1), Q(-1))
I = tuple(tuple(Q(j == k) for j in D) for k in D)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def mv(a, x):
    return tuple(dot(row, x) for row in a)


def square(a):
    cols = tuple(zip(*a, strict=True))
    return tuple(tuple(dot(row, c) for c in cols) for row in a)


def add(a, b, t=Q(1)):
    return tuple(tuple(a[j][k] + t * b[j][k] for k in D) for j in D)


def symmetric(x, y):
    return tuple(tuple(x[j] * y[k] + y[j] * x[k] for k in D) for j in D)


def projector(v):
    norm2 = dot(v, v)
    return tuple(tuple(Q(x * y, norm2) for y in v) for x in v)


def minor(a, rows, cols):
    r, s = rows
    i, j = cols
    return a[r][i] * a[s][j] - a[r][j] * a[s][i]


def determinant(a):
    return sum(
        (-1) ** k * a[0][k] * minor(a, (1, 2), [j for j in D if j != k]) for k in D
    )


def charpoly(a):
    """Descending coefficients of det(lambda I - a) on the three-coordinate block."""
    trace = sum(a[j][j] for j in D)
    middle = sum(minor(a, pair, pair) for pair in combinations(D, 2))
    return (1, -trace, middle, -determinant(a))


def nullity(a):
    if determinant(a):
        return 0
    if any(minor(a, r, c) for r in combinations(D, 2) for c in combinations(D, 2)):
        return 1
    return 2 if any(x for row in a for x in row) else 3


def eigenpair(a, v, value):
    return any(v) and mv(a, v) == tuple(value * x for x in v)


def evaluate(c):
    # A rational orthonormal frame, deliberately away from the coordinate axes.
    u, v, t = (
        tuple(Q(x, 3) for x in row) for row in ((1, 2, 2), (2, 1, -2), (2, -2, 1))
    )
    s = Q(isqrt(c.denominator**2 - c.numerator**2), c.denominator)
    assert c * c + s * s == 1
    w = tuple(c * x + s * y for x, y in zip(v, t, strict=True))
    assert dot(u, v) == dot(u, w) == 0 and dot(v, w) == c
    assert dot(u, u) == dot(v, v) == dot(w, w) == 1
    a, b = symmetric(u, v), symmetric(u, w)
    matrix = add(square(a), square(b))
    assert matrix == add(
        add(projector(u), projector(u)), add(projector(v), projector(w))
    )
    polynomial = charpoly(matrix)
    assert polynomial == (1, -4, 5 - c * c, -2 * (1 - c * c))
    eigenvalues = (Q(2), 1 + abs(c), 1 - abs(c))
    for x in eigenvalues:
        assert sum(k * x ** (3 - i) for i, k in enumerate(polynomial)) == 0
    top, second, _ = eigenvalues
    dim = nullity(add(matrix, I, -top))
    gap = top - second
    assert dim == (1 if gap else 2)
    sign = 1 if c >= 0 else -1
    runner = tuple(x + sign * y for x, y in zip(v, w, strict=True))
    assert dot(u, runner) == 0
    assert eigenpair(matrix, u, top) and eigenpair(matrix, runner, second)
    # For symmetric perturbations of operator norm e the two eigenvalues can
    # each shift by at most e. This rank-two perturbation attains the tie at
    # e=gap/2. At exact coincidence, any positive e selects the runner instead.
    direction = add(projector(runner), projector(u), -1)
    radius = gap / 2
    tied = add(matrix, direction, radius)
    assert nullity(add(tied, I, -(top - radius))) == 2
    e = radius + Q(1, 10**9)
    moved = add(matrix, direction, e)
    assert eigenpair(moved, runner, second + e) and eigenpair(moved, u, top - e)
    assert second + e > top - e
    return {
        "cosine": c,
        "matrix": matrix,
        "charpoly": polynomial,
        "eigenvalues": eigenvalues,
        "gap": gap,
        "unique_axis": dim == 1,
        "top_dimension": dim,
        "inverse_gap": 1 / gap if gap else None,
        "tie_radius": radius,
        "tie_value": top - radius,
        "swap_norm": e,
        "swap_verified": True,
    }


def study():
    rows = [evaluate(c) for c in COSINES]
    return {
        "rows": rows,
        "all_gaps": all(r["gap"] == 1 - abs(r["cosine"]) for r in rows),
        "unique_count": sum(r["unique_axis"] for r in rows),
        "ambiguous": [r["cosine"] for r in rows if not r["unique_axis"]],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
