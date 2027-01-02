"""FIREFINCH. Identify amplitudes, directions, prior and noise from two runs."""

import json
from fractions import Fraction as Q
from itertools import product
from math import isqrt

A, D, RHO = Q(7, 5), Q(8, 5), Q(1, 2)
PRIOR = {1: Q(2, 5), -1: Q(1, 5), 0: Q(2, 5)}
U = (Q(1), Q(0))
PLUS = (Q(3, 5), Q(4, 5))
MINUS = (-Q(4, 5), Q(3, 5))
NOISE = ((Q(1), Q(1, 4)), (Q(1, 4), Q(3, 4)))
SIGNS = (-1, 1)
INDEX = range(2)
ZERO = ((Q(0), Q(0)), (Q(0), Q(0)))


def root(q):
    value = Q(isqrt(q.numerator), isqrt(q.denominator))
    assert value * value == q
    return value


def dot(x, y):
    return sum(x[i] * y[i] for i in INDEX)


def outer(x, y):
    return tuple(tuple(a * b for b in y) for a in x)


def add(m, n, scale=1):
    return tuple(tuple(m[i][j] + scale * n[i][j] for j in INDEX) for i in INDEX)


def trace(m):
    return m[0][0] + m[1][1]


def command(b, i, c, o):
    axis = PLUS if c == 1 else MINUS
    return tuple(A * b[i] * U[j] + D * o * c * b[1 - i] * axis[j] for j in INDEX)


def moments():
    same = [ZERO, ZERO]
    signed = [ZERO, ZERO]
    second = [ZERO, ZERO]
    m0 = m1 = ZERO
    mass = Q(0)
    for c, b0, b1, o, s, j in product(PRIOR, SIGNS, SIGNS, SIGNS, SIGNS, SIGNS):
        weight = PRIOR[c] * (1 + j * RHO * c) / 32
        mass += weight
        x = [command((b0, b1), i, c, o) for i in INDEX]
        for i in INDEX:
            y = command((b0, b1), i, c, s * o)
            # Independent centered noise survives only on the same observation.
            xy = outer(x[i], y)
            same[i] = add(same[i], xy, weight)
            signed[i] = add(signed[i], xy, weight * s)
            second[i] = add(second[i], add(outer(x[i], x[i]), NOISE), weight)
        cross = outer(x[0], x[1])
        m0 = add(m0, cross, weight * o)
        m1 = add(m1, cross, weight * o * j / RHO)
    assert mass == 1
    assert all(pair[0] == pair[1] for pair in (same, signed, second))
    return {"P": same[0], "V": signed[0], "L": second[0], "M0": m0, "M1": m1}


def main_axis(p):
    a = root(trace(p))
    # Pick the sign with positive pivot. The population moment fixes only a line.
    k = max(INDEX, key=lambda i: p[i][i])
    u = tuple(row[k] / (a * root(p[k][k])) for row in p)
    assert dot(u, u) == 1 and p == add(ZERO, outer(u, u), a**2)
    return a, u


def invert(matrix, u):
    mu = tuple(dot(row, u) for row in matrix)
    projection = dot(mu, u) / 2
    return tuple(mu[i] - projection * u[i] for i in INDEX)


def recover(m):
    a, u = main_axis(m["P"])
    sigma = add(add(m["L"], m["P"], -1), m["V"], -1)
    z = {}
    for sign in SIGNS:
        matrix = add(ZERO, add(m["M1"], m["M0"], sign), 1 / (2 * a))
        z[sign] = invert(matrix, u)
    lengths = {k: root(dot(v, v)) for k, v in z.items()}
    d = trace(m["V"]) / sum(lengths.values())
    p = {k: length / d for k, length in lengths.items()}
    p[0] = 1 - sum(p.values())
    return {
        "a": a,
        "d": d,
        "u": u,
        "Sigma": sigma,
        "z_plus": z[1],
        "z_minus": z[-1],
        "v_plus": tuple(x / lengths[1] for x in z[1]),
        "v_minus": tuple(x / lengths[-1] for x in z[-1]),
        "p": p,
    }


def study():
    m = moments()
    fitted = recover(m)
    expected_v = add(
        add(ZERO, outer(PLUS, PLUS), D**2 * PRIOR[1]),
        outer(MINUS, MINUS),
        D**2 * PRIOR[-1],
    )
    checks = {
        "P": m["P"] == add(ZERO, outer(U, U), A**2),
        "V": m["V"] == expected_v,
        "Sigma": fitted["Sigma"] == NOISE,
        "z_plus": fitted["z_plus"] == tuple(D * PRIOR[1] * x for x in PLUS),
        "z_minus": fitted["z_minus"] == tuple(D * PRIOR[-1] * x for x in MINUS),
        "directions": (fitted["u"], fitted["v_plus"], fitted["v_minus"])
        == (U, PLUS, MINUS),
        "amplitudes": (fitted["a"], fitted["d"]) == (A, D),
        "prior": fitted["p"] == PRIOR,
    }
    assert all(checks.values())
    return {"moments": m, "recovered": fitted, "checks": checks}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
