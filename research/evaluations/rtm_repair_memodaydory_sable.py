"""SABLE. Code two delayed questions in three key coordinates per column."""

import json
from fractions import Fraction as Q
from itertools import combinations, product

H = ((1, 1, -1, -1), (1, -1, 1, -1), (1, -1, -1, 1))
SIGNS = tuple(product((-1, 1), repeat=4))
RADIUS = Q(1, 32)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def sign(value):
    return 1 if value > 0 else -1


def encode(x, packed=True):
    x = tuple(x)
    if len(x) != 4 or any(a not in (-1, 1) for a in x):
        raise ValueError("expected four signs")
    a, b, c = (Q(dot(row, x), 4) for row in H)
    return (a + Q(sum(x), 32) if packed else a, b, c)


def half(x):
    return Q(round(2 * x), 2)


def decode(state):
    """Round contrasts. Threshold only after adding the unrounded recovered mean."""
    a, b, c = map(Q, state)
    first = half(a)
    mean = 8 * (a - first)
    contrasts = (first, half(b), half(c))
    return tuple(sign(mean + dot(col, contrasts)) for col in zip(*H, strict=True))


def bf16_exact(value):
    """Exact normal or subnormal representability, including signed inputs."""
    x = abs(Q(value))
    if not x:
        return True
    if x.denominator & (x.denominator - 1):
        return False
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if exponent > 127:
        return False
    scaled = x / Q(2) ** max(exponent - 7, -133)
    return scaled.denominator == 1 and scaled <= 255


def distance(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def geometry(packed):
    table = {x: encode(x, packed) for x in SIGNS}
    nearest = min(
        (distance(table[x], table[y]), x, y) for x, y in combinations(SIGNS, 2)
    )
    d, left, right = nearest
    states = set(table.values())
    pairs = {(s, t) for s in states for t in states}
    singletons = sum(list(table.values()).count(v) == 1 for v in states)
    # A midpoint at radius d/2 is compatible with both input vectors.
    midpoint = tuple(
        (a + b) / 2 for a, b in zip(table[left], table[right], strict=True)
    )
    if (
        distance(midpoint, table[left]) != d / 2
        or distance(midpoint, table[right]) != d / 2
    ):
        raise ArithmeticError("invalid midpoint")
    return {
        "states": len(states),
        "two_column_states": len(pairs),
        "unambiguous_inputs": singletons,
        "unambiguous_pairs": singletons**2,
        "bf16_exact": all(bf16_exact(v) for row in states for v in row),
        "distance": d,
        "closest": [left, right],
        "midpoint": midpoint,
        "first_ambiguous_radius": d / 2,
        "closed_balls_disjoint": d > 2 * RADIUS,
    }


def reconstruction():
    # At radius r the first coordinate stays within 1/8+r of its
    # correct half-grid point. Other contrasts start exactly on the grid.
    # Once rounded, the only error in the inverse is 8*e_0 in the mean.
    slack = Q(1, 4) - (Q(1, 8) + RADIUS)
    margin = 1 - 8 * RADIUS
    if slack <= 0 or margin <= 0:
        raise ArithmeticError("insufficient margin for a closed box")
    count = 0
    for x in SIGNS:
        s = encode(x)
        if decode(s) != x:
            raise ArithmeticError("incorrect sign reconstruction")
        for delta in product((-RADIUS, RADIUS), repeat=3):
            if decode(tuple(a + b for a, b in zip(s, delta, strict=True))) != x:
                raise ArithmeticError("incorrect boundary classification")
            count += 1
    pairs = 0
    for x, y in product(SIGNS, repeat=2):
        events = tuple(zip(x, y, strict=True))
        recovered = tuple(zip(decode(encode(x)), decode(encode(y)), strict=True))
        if events != recovered:
            raise ArithmeticError("incorrect event ordering")
        pairs += 1
    return {
        "pairs": pairs,
        "column_corners": count,
        "rounding_slack": slack,
        "reconstructed_margin": margin,
    }


def linear_obstruction():
    """The two opposite orthants of a left-null normal cannot both be realized.

    For any four affine scores in three coordinates, a nonzero left null
    normal gives a constant weighted score. Matching its signs requires a
    nonnegative weighted score. Matching the opposite requires nonpositive.
    Zero maps to minus, so at least one of these two constraints is strict.
    In this particular code the positive and negative classes for positions
    2 and 3 even have intersecting convex hulls at the origin.
    """
    matrix = tuple(
        tuple(Q(v, 4) + (Q(1, 32) if i == 0 else 0) for v in row)
        for i, row in enumerate(H)
    )
    kernel = (7, 7, 9, 9)
    if any(dot(row, kernel) for row in matrix):
        raise ArithmeticError("invalid kernel vector")
    a, b, c = (r[:3] for r in matrix)
    minor = sum(
        a[i] * (b[(i + 1) % 3] * c[(i + 2) % 3] - b[(i + 2) % 3] * c[(i + 1) % 3])
        for i in range(3)
    )
    if not minor:
        raise ArithmeticError("rank below three")
    x, y = (1, 1, 1, 1), (-1, -1, 1, 1)
    if any(8 * u + v for u, v in zip(encode(x), encode(y), strict=True)):
        raise ArithmeticError("positive convex hull misses zero")
    if any(
        encode(tuple(-s for s in p)) != tuple(-t for t in encode(p)) for p in (x, y)
    ):
        raise ArithmeticError("negative convex hull misses zero")
    # Scores for positions 0 and 1 equal x_i - 7(x_2+x_3)/18.
    rows = ((Q(16, 9), 1, 1), (Q(16, 9), -1, -1))
    margin = min(
        bits[i] * dot(row, encode(bits)) for i, row in enumerate(rows) for bits in SIGNS
    )
    if margin <= 0:
        raise ArithmeticError("invalid linear separators")
    return {
        "rank": 3,
        "minor": minor,
        "kernel": kernel,
        "all_four_linear": False,
        "linear_positions": [0, 1],
        "separators": rows,
        "margin": margin,
        "impossible_positions": [2, 3],
        "positive_witness": [x, y],
        "negative_witness": [tuple(-s for s in p) for p in (x, y)],
        "weights": [Q(8, 9), Q(1, 9)],
        "zero_label": sign(0),
    }


def evaluate():
    return {
        "radius": RADIUS,
        "centered": geometry(False),
        "packed": geometry(True),
        "reconstruction": reconstruction(),
        "linear": linear_obstruction(),
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, default=str, separators=(",", ":")))
