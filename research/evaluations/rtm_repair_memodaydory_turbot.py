"""TURBOT. Exact feature dimensions for one and two binary cube questions."""

import json
from fractions import Fraction as Q
from itertools import combinations, pairwise, product
from math import prod

SIGNS = (-1, 1)
CUBE = tuple(product(SIGNS, repeat=3))
ONE = (Q(1),) * len(CUBE)
AXES = tuple(
    tuple(Q(s * int(i == j)) for j in range(3)) for i in range(3) for s in SIGNS
)
# All three strict triangle inequalities hold for magnitudes (2, 2, 1).
OBLIQUE = tuple((Q(2 * a, 3), Q(2 * b, 3), Q(c, 3)) for a, b, c in CUBE)
DIRECTIONS = AXES + OBLIQUE
MASKS = tuple(group for n in range(4) for group in combinations(range(3), n))
BASIS = tuple(tuple(prod(b[i] for i in group) for b in CUBE) for group in MASKS)


def dot(u, v):
    return sum(x * y for x, y in zip(u, v, strict=True))


def multiply(u, v):
    return tuple(x * y for x, y in zip(u, v, strict=True))


def matrix_rank(rows):
    """Rational elimination. Each row is a function on the eight atoms."""
    pivots = {}
    for row in rows:
        work = list(map(Q, row))
        for j in range(len(work)):
            if not work[j]:
                continue
            if j not in pivots:
                pivots[j] = tuple(v / work[j] for v in work)
                break
            factor = work[j]
            work = [v - factor * c for v, c in zip(work, pivots[j], strict=True)]
    return len(pivots)


def signed(q, noisy):
    """Expected answer sign conditional on each cube point."""
    if dot(q, q) != 1:
        raise ValueError("unit query required")
    values = tuple(dot(q, b) for b in CUBE)
    # Cauchy-Schwarz for every unit direction gives (q.B)^2 <= 3 < 4.
    if any(v * v > 3 for v in values):
        raise ArithmeticError("invalid inner product")
    if noisy:
        return tuple(Q(v, 2) for v in values)
    if 0 in values:
        raise ValueError("query on a deterministic boundary")
    return tuple(Q(1 if v > 0 else -1) for v in values)


def plus(row):
    return tuple((1 + s) / 2 for s in row)


def expansion(row):
    """Walsh coefficients in degree order 0,1,2,3."""
    return tuple(Q(dot(row, character), 8) for character in BASIS)


def support(rows):
    used = set()
    for row in rows:
        coeff = expansion(row)
        used.update(i for i, a in enumerate(coeff) if a)
        if tuple(dot(coeff, col) for col in zip(*BASIS, strict=True)) != row:
            raise ArithmeticError("Walsh reconstruction failed")
    return sorted(used)


def dimensions(noisy):
    signs = tuple(signed(q, noisy) for q in DIRECTIONS)
    singles = tuple(map(plus, signs))
    # The negative sign is covered by direction reversal. Products require two
    # conditionally independent answer noises, even for repeated directions.
    pairs = tuple(multiply(x, y) for x, y in product(singles, repeat=2))
    full = (ONE,) + singles + pairs
    checks = {}
    for name, rows in (
        ("signed", signs),
        ("single_probability", singles),
        ("single_and_joint", full),
    ):
        ids = support(rows)
        rank = matrix_rank(rows)
        if rank != len(ids):
            raise ArithmeticError("witnesses do not span their Walsh upper bound")
        checks[name] = {
            "rank": rank,
            "basis": [MASKS[i] for i in ids],
            "without_known_constant": rank - int(0 in ids),
        }
    # All deterministic signs are odd under B -> -B, while noisy signs
    # are linear. Products add only even terms up to degree two on this cube.
    odd = [1, 2, 3] if noisy else [1, 2, 3, 7]
    if support(signs) != odd or checks["single_and_joint"]["rank"] != (
        7 if noisy else 8
    ):
        raise ArithmeticError("unexpected span")
    return checks


def sphere(t):
    """Rational point on the unit circle, also defined for real t."""
    t = Q(t)
    return ((1 - t * t) / (1 + t * t), 2 * t / (1 + t * t), Q())


def continuum():
    # For E[B]=(1,0,0), p(t)=(3+t^2)/(4*(1+t^2)). For all real 0<=s<t,
    # p(s)-p(t)=(t^2-s^2)/(2*(1+s^2)*(1+t^2)) > 0.
    law = tuple(Q(int(a == 1), 4) for a, _, _ in CUBE)
    ts = tuple(Q(i, 32) for i in range(33))
    scores = [dot(law, plus(signed(sphere(t), True))) for t in ts]
    for i, (s, t) in enumerate(pairwise(ts)):
        if scores[i] - scores[i + 1] != (t * t - s * s) / (
            2 * (1 + s * s) * (1 + t * t)
        ):
            raise ArithmeticError("wrong score slope")
    return {
        "distinct_rational_witnesses": len(set(scores)),
        "endpoints": [str(scores[0]), str(scores[-1])],
        "nonconstant_range": "continuum",
        "zero_mean_score": "1/2",
    }


def distribution(m1=Q(), m2=Q(), corr=Q(), triple=Q()):
    law = tuple(
        Q(1 + m1 * a + m2 * b + corr * a * b + triple * a * b * c, 8)
        for a, b, c in CUBE
    )
    if min(law) < 0 or sum(law) != 1:
        raise ValueError("invalid history weights")
    return law


def joint(law, x, y):
    """Ordered ++,+-,-+,-- masses for independent noises given B."""
    a, b = signed(x, True), signed(y, True)
    return tuple(
        dot(law, multiply(plus(tuple(s * z for z in a)), plus(tuple(t * z for z in b))))
        for s, t in product((1, -1), repeat=2)
    )


def witnesses():
    triple_laws = [distribution(triple=Q(s, 2)) for s in SIGNS]
    delta = tuple(a - b for a, b in zip(*triple_laws, strict=True))
    # All noisy pairs for arbitrary directions lie in this seven-dimensional space.
    if any(dot(delta, v) for v in BASIS[:-1]) or not dot(delta, BASIS[-1]):
        raise ArithmeticError("wrong triple contrast")
    rows = [plus(signed(x, True)) for x in DIRECTIONS]
    if any(dot(delta, multiply(u, v)) for u, v in product(rows, repeat=2)):
        raise ArithmeticError("a noisy pair leaked the triple moment")
    majority = plus(signed(OBLIQUE[-1], False))
    det = [dot(p, majority) for p in triple_laws]
    if det[0] == det[1]:
        raise ArithmeticError("majority should depend on the triple")
    x, y = AXES[1], AXES[3]
    histories = []
    for s in SIGNS:
        law = distribution(Q(1, 4), Q(1, 8), Q(s, 2))
        counts = [v * 64 for v in law]
        if any(v.denominator != 1 for v in counts):
            raise ArithmeticError("not an empirical distribution")
        probs = joint(law, x, y)
        answers = ("++", "+-", "-+", "--")
        best = max(probs)
        if sum(probs) != 1 or probs.count(best) != 1:
            raise ArithmeticError("expected a unique joint optimum")
        histories.append(
            {
                "counts": list(map(int, counts)),
                "single_positive": [str(probs[0] + probs[1]), str(probs[0] + probs[2])],
                "joint": list(map(str, probs)),
                "best": answers[probs.index(best)],
            }
        )
    left, right = histories
    if (
        left["single_positive"] != right["single_positive"]
        or left["best"] == right["best"]
    ):
        raise ArithmeticError("not a marginal alias")
    return {
        "triple_means": [str(dot(p, BASIS[-1])) for p in triple_laws],
        "deterministic_majority_positive": list(map(str, det)),
        "noisy_pairs_checked": len(rows) ** 2,
        "cube_order": CUBE,
        "joint_order": ["++", "+-", "-+", "--"],
        "queries": ["e1", "e2"],
        "histories": histories,
    }


def audit():
    if len({signed(q, False) for q in DIRECTIONS}) != 14:
        raise ArithmeticError("missing deterministic region")
    if any(
        dot(a, b) != 8 * int(i == j)
        for i, a in enumerate(BASIS)
        for j, b in enumerate(BASIS)
    ):
        raise ArithmeticError("nonorthogonal basis")
    return {
        "directions": 14,
        "norm_squared_bound": 3,
        "basis_indices": "zero_based",
        "deterministic": dimensions(False),
        "noisy": dimensions(True),
        "continuous_scores": continuum(),
        "witnesses": witnesses(),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":")))
