"""SERIN: recover oblique relation axes and audit Gaussian hypothesis order.

With unit u, M u = v + (u.v) u and u.Mu = 2(u.v). The correction therefore
recovers v without imposing orthogonality. For each command the square of
its mean contributes a^2 + d^2 C^2 + 2ad OC (u.v) b0 b1. Both commands
contribute the same cross term. A numerical grid supplies witnesses, while
the coefficient check covers arbitrary real command vectors.
"""

import json
from fractions import Fraction as F
from itertools import combinations, product

A = F(6, 5)
D = F(9, 5)
VAR = F(4, 5) ** 2
U = (F(1), F(0))
V = {1: (F(3, 5), F(4, 5)), -1: (F(-4, 5), F(3, 5)), 0: (F(0), F(0))}
SIGNS = (-1, 1)
GRID = (-2, -1, 0, 1, 2)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def matrix(u, v):
    return tuple(
        tuple(a * d + b * c for c, d in zip(u, v, strict=True))
        for a, b in zip(u, v, strict=True)
    )


def recover(m, u):
    mu = tuple(dot(row, u) for row in m)
    half = dot(u, mu) / 2
    return tuple(y - half * x for x, y in zip(u, mu, strict=True))


def means(o, c, b):
    return tuple(
        tuple(
            A * b[i] * x + D * o * c * b[1 - i] * y
            for x, y in zip(U, V[c], strict=True)
        )
        for i in range(2)
    )


def gaussian(x, mu):
    """Remove -sum_i ||x_i||²/(2 sigma²) - a²/sigma² and normalizing terms."""
    distance = sum(
        (z - m) ** 2 for z, m in zip(x[0] + x[1], mu[0] + mu[1], strict=True)
    )
    return (dot(x[0], x[0]) + dot(x[1], x[1]) + 2 * A**2 - distance) / (2 * VAR)


def internal(x, o, c, b):
    v = V[c]
    h = tuple(A * dot(U, x[i]) + D * o * c * dot(v, x[1 - i]) for i in range(2))
    penalty = -((D * c) ** 2) / VAR
    cross = -2 * A * D * o * c * dot(U, v) * b[0] * b[1] / VAR
    truncated = dot(h, b) / VAR + penalty
    return {
        "h": h,
        "cross": cross,
        "penalty": penalty,
        "without_cross": truncated,
        "full": truncated + cross,
    }


def check_coefficients(o, c, b, mu):
    # Both scores are affine in x after removing the common quadratic.
    zero = ((0, 0), (0, 0))
    assert gaussian(zero, mu) == internal(zero, o, c, b)["full"]
    for basis in product((0, 1), repeat=4):
        if sum(basis) == 1:
            x = (basis[:2], basis[2:])
            assert gaussian(x, mu) == internal(x, o, c, b)["full"]


def reversal(left, right):
    return (left["full"] - right["full"]) * (
        left["without_cross"] - right["without_cross"]
    ) < 0


def study():
    axes = {}
    for c in SIGNS:
        v = V[c]
        m = matrix(U, v)
        reconstructed = recover(m, U)
        assert dot(U, U) == dot(v, v) == 1 and reconstructed == v
        axes[str(c)] = {"matrix": m, "recovered": reconstructed, "overlap": dot(U, v)}
    examples = {}
    checks = 0
    for o in SIGNS:
        hypotheses = [
            (c, b, means(o, c, b)) for c in (1, -1, 0) for b in product(SIGNS, repeat=2)
        ]
        for c, b, mu in hypotheses:
            check_coefficients(o, c, b, mu)
        for flat in product(GRID, repeat=4):
            x = (flat[:2], flat[2:])
            scores = []
            for c, b, mu in hypotheses:
                model = internal(x, o, c, b)
                direct = gaussian(x, mu)
                assert direct == model["full"]
                checks += 1
                scores.append({"C": c, "b": b, "direct": direct, **model})
            if len(examples) == 3:
                continue
            for left, right in combinations(scores, 2):
                if not reversal(left, right):
                    continue
                if left["C"] == right["C"]:
                    category = str(left["C"])
                elif left["C"] * right["C"] == -1 and left["b"] == right["b"]:
                    category = "opposite_relations"
                else:
                    continue
                examples.setdefault(
                    category, {"O": o, "x": x, "left": left, "right": right}
                )
    assert examples
    return {
        "axes": axes,
        "grid": GRID,
        "score_checks": checks,
        "coefficient_checks": len(SIGNS) * 12 * 5,
        "exact_match": True,
        "reversals": examples,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
