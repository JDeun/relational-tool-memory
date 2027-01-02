"""ICEFISH. Continuous Gaussian questions, with no correctness feedback."""

import json
import math
from fractions import Fraction as Q
from functools import cache
from itertools import product

SIGNS = (-1, 1)
STATES = tuple(product(SIGNS, repeat=3))
AXES = tuple(tuple(s * int(i == j) for j in range(3)) for i in range(3) for s in SIGNS)
QUESTIONS = AXES + STATES
TOTAL = 16**3
SCALE = 10**28
METHODS = (
    "separate",
    "marginal_ties",
    "joint_second",
    "first_ties",
    "joint",
    "preview",
)


def dot(u, v):
    return sum(a * b for a, b in zip(u, v, strict=True))


def classify(w):
    """Map a nonzero-measure interior direction to its oriented representative."""
    if 0 in w:
        raise ValueError("coordinate boundary")
    i = max(range(3), key=lambda k: abs(w[k]))
    gap = 2 * abs(w[i]) - sum(map(abs, w))
    if not gap:
        raise ValueError("triangle boundary")
    signs = tuple(1 if x > 0 else -1 for x in w)
    if gap > 0:
        return tuple(signs[i] * int(j == i) for j in range(3))
    # Every pair of magnitudes outweighs the third, so each majority wins.
    return signs


def truth(q):
    return tuple(i for i, s in enumerate(STATES) if dot(q, s) > 0)


POSITIVE = tuple(map(truth, QUESTIONS))
BOTH = tuple(tuple(tuple(k for k in a if k in b) for b in POSITIVE) for a in POSITIVE)


def directions():
    count = boundaries = 0
    seen = set()
    for w in product(range(-5, 6), repeat=3):
        try:
            q = classify(w)
        except ValueError:
            boundaries += 1
            continue
        if truth(w) != truth(q):
            raise ArithmeticError("weighted sign classification failed")
        count += 1
        seen.add(q)
    tables = set(POSITIVE)
    classes = {min(t, tuple(k for k in range(8) if k not in t)) for t in tables}
    if seen != set(QUESTIONS) or len(tables) != 14 or len(classes) != 7:
        raise ArithmeticError("missing direction")
    return {
        "interior": count,
        "boundaries_skipped": boundaries,
        "oriented": len(tables),
        "mod_sign": len(classes),
    }


def atan_bounds(x):
    """Alternating expansion with a lower sum and its next positive term."""
    if not 0 < x < 1:
        raise ValueError("atan series expects a positive argument below one")
    term = x
    lower = Q(0)
    for k in range(24):
        lower += term / (2 * k + 1)
        term *= -x * x
    return lower, lower + term / 49


@cache
def axis_bounds():
    # The octant triangle has vertices e1, (e1+e2)/sqrt(2), (e1+e3)/sqrt(2).
    # tan(Omega/2)=|det|/(1+sum of pairwise dot products)=3-2*sqrt(2).
    # One coordinate dominates with probability p=4*atan(3-2*sqrt(2))/pi.
    unit = 10**36
    root = math.isqrt(2 * unit**2)
    a = atan_bounds(3 - 2 * Q(root + 1, unit))[0]
    b = atan_bounds(3 - 2 * Q(root, unit))[1]
    l, r = atan_bounds(Q(1, 5))
    u, v = atan_bounds(Q(1, 239))
    lo = 4 * a / (16 * r - 4 * u)
    hi = 4 * b / (16 * l - 4 * v)
    return math.floor(lo * SCALE), math.ceil(hi * SCALE)


def geometry():
    lo, hi = axis_bounds()
    area = 2 * math.atan2(0.5, 1.5 + math.sqrt(2))
    p = area / (math.pi / 2)
    # Independent polar integration about e1. theta < atan(1/(cos phi+sin phi)).
    n = 2048
    h = math.pi / (2 * n)

    def strip(i):
        t = math.cos(h * i) + math.sin(h * i)
        return 1 - t / math.hypot(1, t)

    check = (
        h
        * math.fsum(
            (1 if i in (0, n) else 4 if i % 2 else 2) * strip(i) for i in range(n + 1)
        )
        / 3
    )
    if abs(check - area) > 1e-12 or abs(p - lo / SCALE) > 1e-15 or hi - lo > 2:
        raise ArithmeticError("solid angle checks disagree")
    return {
        "octant_triangle": area,
        "quadrature": check,
        "absolute_error": abs(check - area),
        "one_axis_mod_sign": p,
        "one_majority_mod_sign": (1 - 3 * p) / 4,
        "one_oriented_axis": p / 2,
        "one_oriented_majority": (1 - 3 * p) / 8,
        "p_bounds_scaled": [lo, hi],
        "p_scale": SCALE,
    }


def masses(means):
    # Means are signed numerators in eighths. State probabilities share denominator 16^3.
    weights = tuple(
        math.prod(8 + s * m for s, m in zip(state, means, strict=True))
        for state in STATES
    )
    if sum(weights) != TOTAL or min(weights) < 0:
        raise ArithmeticError("invalid sign law")
    marginal = tuple(sum(weights[k] for k in ids) for ids in POSITIVE)
    overlap = tuple(tuple(sum(weights[k] for k in ids) for ids in row) for row in BOTH)
    return marginal, overlap


def gap_bounds(a, b):
    """Bounds for the expected hit difference times SCALE*8*TOTAL.

    With axis and majority integer sums (A,M), the numerator is 4p*A+(1-3p)*M.
    """
    lo, hi = axis_bounds()
    m = a[1] - b[1]
    s = 4 * (a[0] - b[0]) - 3 * m
    return SCALE * m + min(lo * s, hi * s), SCALE * m + max(lo * s, hi * s)


def compare(a, b):
    if a == b:
        return 0
    lo, hi = gap_bounds(a, b)
    if lo > 0:
        return 1
    if hi < 0:
        return -1
    raise ArithmeticError("insufficient precision for policy order")


def first_case(i, marginal, overlap):
    """Only the first question is known when the first sign is selected.

    Each row's two entries are *unconditional* joint masses. The policy
    maximizes over columns without ever observing that the chosen row is true.
    """
    m = marginal[i]
    f = int(2 * m < TOTAL)
    separate = [0, 0]
    preview = [0, 0]
    restricted = [[0, 0], [0, 0]]
    free = [[0, 0], [0, 0]]
    counts = {"second_strict": 0, "second_tie_gain": 0, "second_marginal_tie": 0}
    for j, n in enumerate(marginal):
        t = overlap[i][j]
        cells = ((t, m - t), (n - t, TOTAL - m - n + t))
        kind = int(j >= 6)
        s = int(2 * n < TOTAL)
        separate[kind] += cells[f][s]
        preview[kind] += max(max(cells[0]), max(cells[1]))
        tied = 2 * n == TOTAL
        for r in (0, 1):
            best = max(cells[r])
            free[r][kind] += best
            restricted[r][kind] += best if tied else cells[r][s]
        counts["second_marginal_tie"] += tied
        if max(cells[f]) > cells[f][s]:
            counts["second_tie_gain" if tied else "second_strict"] += 1
    g = int(compare(free[1], free[0]) > 0)
    tied = 2 * m == TOTAL
    r = int(compare(restricted[1], restricted[0]) > 0) if tied else f
    values = {
        "separate": separate,
        "marginal_ties": restricted[r],
        "joint_second": free[f],
        "first_ties": free[g if tied else f],
        "joint": free[g],
        "preview": preview,
    }
    return values, counts, f, g, free


def weighted(sums):
    # Each axis direction has weight 4p/8, each majority (1-3p)/8.
    p = sum(axis_bounds()) / (2 * SCALE)
    return (4 * p * sums[0] + (1 - 3 * p) * sums[1]) / (8 * TOTAL)


def analyze():
    totals = {name: [[0, 0], [0, 0]] for name in METHODS}
    counts = dict.fromkeys(
        (
            "first_marginal_tie",
            "first_joint_tie",
            "first_changed",
            "first_changed_on_marginal_tie",
            "first_strict_minority",
            "joint_beats_marginal_ties",
            "joint_beats_separate",
            "preview_beats_joint",
            "second_marginal_tie",
            "second_strict",
            "second_tie_gain",
        ),
        0,
    )
    closest = None
    examples = {}
    size = 0
    for means in product(range(-7, 8), repeat=3):
        marginal, overlap = masses(means)
        size += 1
        for i, q in enumerate(QUESTIONS):
            values, extra, f, g, free = first_case(i, marginal, overlap)
            for key, n in extra.items():
                counts[key] += n
            tied = 2 * marginal[i] == TOTAL
            changed = f != g
            joint_tie = free[0] == free[1]
            counts["first_marginal_tie"] += tied
            counts["first_joint_tie"] += joint_tie
            counts["first_changed"] += changed
            counts["first_changed_on_marginal_tie"] += changed and tied
            strict = changed and not tied and not joint_tie
            counts["first_strict_minority"] += strict
            groups = {
                "first_strict_minority": strict,
                "first_marginal_tie_gain": changed and tied and not joint_tie,
            }
            for better, worse in (
                ("joint", "marginal_ties"),
                ("joint", "separate"),
                ("preview", "joint"),
            ):
                order = compare(values[better], values[worse])
                if order < 0:
                    raise ArithmeticError("nested decision spaces out of order")
                counts[better + "_beats_" + worse] += order > 0
            if not joint_tie:
                gap = gap_bounds(free[g], free[1 - g])[0]
                closest = gap if closest is None else min(closest, gap)
            for key, condition in groups.items():
                if condition and key not in examples:
                    examples[key] = {
                        "means_eighths": means,
                        "question": q,
                        "positive_mass": marginal[i],
                        "first_marginal": 1 - 2 * f,
                        "first_joint": 1 - 2 * g,
                        "positive_then_best": free[0],
                        "negative_then_best": free[1],
                        "gain": weighted(free[g]) - weighted(free[f]),
                    }
            for name, pair in values.items():
                row = totals[name][int(i >= 6)]
                row[0] += pair[0]
                row[1] += pair[1]
    # Uniform grid of priors, weighted *independent* Gaussian question draws.
    p = sum(axis_bounds()) / (2 * SCALE)
    rates = {
        k: (4 * p * weighted(t[0]) + (1 - 3 * p) * weighted(t[1])) / (8 * size)
        for k, t in totals.items()
    }
    return {
        "priors": size,
        "first_cases": size * 14,
        "ordered_cases": size * 14**2,
        "counts": counts,
        "examples": examples,
        "mass_denominator": TOTAL,
        "weighted_rates": rates,
        "mass_by_first_then_second_axis_or_majority": totals,
        "min_nonzero_first_gap_lower": closest / (8 * TOTAL * SCALE),
    }


def audit():
    return {"directions": directions(), "geometry": geometry(), "policies": analyze()}


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":")))
