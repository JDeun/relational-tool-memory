"""BLUEBILL. Repeat linkage bias with exact squared amplitude estimates."""

import json
from fractions import Fraction as Q
from itertools import product
from math import isqrt

A, D, RHO = Q(7, 5), Q(8, 5), Q(1, 2)
U = (Q(1), Q(0))
AXES = {1: (Q(3, 5), Q(4, 5)), -1: (Q(-4, 5), Q(3, 5)), 0: (Q(0), Q(0))}
PRIOR = {1: Q(2, 5), -1: Q(1, 5), 0: Q(2, 5)}
NOISE = ((Q(1), Q(1, 4)), (Q(1, 4), Q(3, 4)))
LINKS = (Q(1), Q(3, 4), Q(1, 4), Q(0))
SIGNS = (-1, 1)
PAIR = tuple(product(SIGNS, repeat=2))
IDX = range(2)
ZERO = ((Q(0), Q(0)), (Q(0), Q(0)))


def add(a, b, k=Q(1)):
    return tuple(tuple(a[i][j] + k * b[i][j] for j in IDX) for i in IDX)


def scale(a, k):
    return add(ZERO, a, k)


def outer(x, y):
    return tuple(tuple(xi * yj for yj in y) for xi in x)


def trace(a):
    return a[0][0] + a[1][1]


def mean(i, b, c, o):
    return tuple(
        A * b[i] * u + D * o * c * b[1 - i] * v for u, v in zip(U, AXES[c], strict=True)
    )


def second_signs(b, link):
    # A fresh draw can match by chance. Keep the linkage event distinct.
    yield b, link
    for fresh in PAIR:
        yield fresh, (1 - link) / 4


def moments(link):
    # Cross-command and cross-run noise terms have zero mean. The first-run
    # marginal L alone gains the covariance of the centered measurement noise.
    p = v = m0 = m1 = ZERO
    l = NOISE
    for c, o, b, s, j in product(PRIOR, SIGNS, PAIR, SIGNS, SIGNS):
        mass = PRIOR[c] * (1 + j * RHO * c) / 32
        x = [mean(i, b, c, o) for i in IDX]
        cross = outer(*x)
        m0 = add(m0, cross, mass * o)
        m1 = add(m1, cross, mass * o * j / RHO)
        for i in IDX:
            l = add(l, outer(x[i], x[i]), mass / 2)
            for other, prob in second_signs(b, link):
                if prob:
                    pair = outer(x[i], mean(i, other, c, o * s))
                    p = add(p, pair, mass * prob / 2)
                    v = add(v, pair, mass * prob * s / 2)
    return {"P": p, "V": v, "L": l, "M0": m0, "M1": m1}


def exact_root(q):
    y = Q(isqrt(q.numerator), isqrt(q.denominator))
    if y * y != q:
        raise ValueError("not a rational square")
    return y


def projected(matrix, u):
    """Apply (I - uu'/2) to matrix @ u / 2, yielding the vector a*z."""
    half = tuple(sum(row[i] * u[i] for i in IDX) / 2 for row in matrix)
    along = sum(half[i] * u[i] for i in IDX)
    return tuple(half[i] - u[i] * along / 2 for i in IDX)


def recover(m, assumed):
    if not assumed or not trace(m["P"]):
        return None
    p = scale(m["P"], 1 / assumed)
    v = scale(m["V"], 1 / assumed)
    a2 = trace(p)
    # Recover u up to sign and choose the orientation with first coordinate positive.
    first = exact_root(p[0][0] / a2)
    u = (first, p[1][0] / (a2 * first))
    vectors = [projected(add(m["M1"], m["M0"], sign), u) for sign in (1, -1)]
    lengths = [exact_root(sum(x * x for x in axis)) for axis in vectors]
    # Avoid irrational sqrt(link) by keeping a*z, d/a, a^2 and d^2.
    ratio = trace(v) / sum(lengths)
    active = [length / (a2 * ratio) for length in lengths]
    prior = (*active, 1 - sum(active))
    return {
        "a2": a2,
        "d2": a2 * ratio**2,
        "d_over_a": ratio,
        "u": u,
        "axes": [
            tuple(x / r for x in axis) for axis, r in zip(vectors, lengths, strict=True)
        ],
        "prior": prior,
        "active": sum(active),
        "valid_prior": min(prior) >= 0,
        "covariance": add(add(m["L"], p, -1), v, -1),
    }


def evaluate(link):
    m = moments(link)
    p = scale(outer(U, U), A**2)
    v = ZERO
    for c, prob in PRIOR.items():
        v = add(v, outer(AXES[c], AXES[c]), prob * c * c * D**2)
    assert m["P"] == scale(p, link) and m["V"] == scale(v, link)
    assert m["L"] == add(add(p, v), NOISE)
    raw = recover(m, Q(1))
    fixed = recover(m, link)
    ratios = None
    if link:
        ratios = {
            "a2": raw["a2"] / A**2,
            "d2": raw["d2"] / D**2,
            "active": raw["active"] / (1 - PRIOR[0]),
        }
        assert ratios == {"a2": link, "d2": link**3, "active": 1 / link**2}
        assert raw["covariance"] == add(NOISE, add(p, v), 1 - link)
        assert fixed["a2"] == A**2 and fixed["d2"] == D**2
        assert fixed["prior"] == tuple(PRIOR.values()) and fixed["covariance"] == NOISE
        assert fixed["u"] == U and fixed["axes"] == [AXES[1], AXES[-1]]
    else:
        # This reconstruction has no scale or direction from P,V at zero
        # linkage. This says nothing about identifiability from other moments.
        assert raw is None and fixed is None and m["P"] == m["V"] == ZERO
    return {
        "moments": m,
        "naive": raw,
        "corrected": fixed,
        "ratios": ratios,
        "recovered": fixed is not None,
    }


def study():
    rows = {str(link): evaluate(link) for link in LINKS}
    return {
        "rows": rows,
        "state_order": tuple(PRIOR),
        "recovered": [k for k, row in rows.items() if row["recovered"]],
        "invalid_prior": [
            k
            for k, row in rows.items()
            if row["naive"] and not row["naive"]["valid_prior"]
        ],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
