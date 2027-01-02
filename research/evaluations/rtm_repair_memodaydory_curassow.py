"""CURASSOW. Cross-run moments from paired commands under orientation control."""

import json
from fractions import Fraction as Q
from itertools import product

A, D = Q(6, 5), Q(9, 5)
U = (Q(1), Q(0))
V = {1: (Q(3, 5), Q(4, 5)), -1: (Q(-4, 5), Q(3, 5)), 0: (Q(0), Q(0))}
PRIOR = {1: Q(1, 2), -1: Q(1, 4), 0: Q(1, 4)}
SIGNS = (-1, 1)
PAIRS = tuple(product(SIGNS, repeat=2))
I = tuple(tuple(Q(i == j) for j in range(2)) for i in range(2))


def add(left, right, factor=Q(1)):
    return tuple(
        tuple(x + factor * y for x, y in zip(row, col, strict=True))
        for row, col in zip(left, right, strict=True)
    )


def scale(s, matrix):
    return tuple(tuple(s * x for x in row) for row in matrix)


def outer(left, right):
    return tuple(tuple(x * y for y in right) for x in left)


def command(c, o, b, i):
    return tuple(
        A * b[i] * u + D * o * c * b[1 - i] * v for u, v in zip(U, V[c], strict=True)
    )


def orientations(o, fixed, ignored):
    """Return second orientation, intended flip, and conditional event mass."""
    if fixed:
        yield o, False, Q(1)
    else:
        yield o, False, Q(1, 2)
        yield -o, True, (1 - ignored) / 2
        if ignored:
            yield o, True, ignored / 2


def noise_cross(shared):
    # Independent zero-mean errors have zero cross moment regardless of their
    # separate covariance matrices. For shared error, integrate a sign basis
    # realizing I/4. Only the first and second moments enter this calculation.
    out = scale(0, I)
    for z in PAIRS:
        for other in (z,) if shared else PAIRS:
            out = add(out, outer(z, other), Q(1, 16 if shared else 64))
    assert out == scale(Q(1, 4) if shared else 0, I)
    return out


def evaluate(*, fixed=False, redraw=False, ignored=Q(0), shared=False):
    mass = flip = overlap = Q(0)
    moments = [scale(0, I), scale(0, I)]
    for c, prior in PRIOR.items():
        for o, b in product(SIGNS, PAIRS):
            for o2, asked, p in orientations(o, fixed, ignored):
                for b2 in PAIRS if redraw else (b,):
                    w = prior * p / (32 if redraw else 8)
                    mass += w
                    flip += w * (asked and o2 != o)
                    overlap += w * o * o2
                    for i in range(2):
                        x = command(c, o, b, i)
                        y = command(c, o2, b2, i)
                        moments[i] = add(moments[i], outer(x, y), w)
    assert mass == 1 and overlap == (1 if fixed else ignored)
    assert flip == (1 - overlap) / 2
    noise = noise_cross(shared)
    moments = [add(z, noise) for z in moments]
    total = add(*moments)
    mean = scale(Q(1, 2), total)
    target = scale(A**2, outer(U, U))
    aux = scale(0, I)
    for c, p in PRIOR.items():
        aux = add(aux, outer(V[c], V[c]), D**2 * p * c**2)
    prediction = noise if redraw else add(add(target, aux, overlap), noise)
    assert moments[0] == moments[1] == mean == prediction
    # In the stated basis u=e0. Distinguish recovering the full matrix
    # from recovering its unique leading direction up to sign.
    return {
        "per_index": moments,
        "sum": total,
        "mean": mean,
        "expected": prediction,
        "residual": add(mean, target, -1),
        "noise_cross": noise,
        "actual_flip": flip,
        "orientation_product": overlap,
        "target_exact": mean == target,
        "unique_axis": mean[0][1] == mean[1][0] == 0 and mean[0][0] > mean[1][1],
    }


def study():
    rows = {
        "random": evaluate(),
        "fixed": evaluate(fixed=True),
        "redraw": evaluate(redraw=True),
        "ignored": evaluate(ignored=Q(1, 4)),
        "shared": evaluate(shared=True),
    }
    return {
        "target": scale(A**2, outer(U, U)),
        "rows": rows,
        "exact": [k for k, v in rows.items() if v["target_exact"]],
        "axis": [k for k, v in rows.items() if v["unique_axis"]],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
