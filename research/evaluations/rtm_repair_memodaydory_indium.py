"""INDIUM. Identify separate relation and device changes from calibration blocks."""

import json
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, product
from math import comb

RATES = (F(0), F(1, 8), F(1, 4), F(1, 2), F(3, 4), F(1))
SIGNS = (-1, 1)
SOURCES = "NPC"
BLOCKS = (16, 64, 256)


def channel(source, h, d):
    """Mean of one product observed on one fresh tool."""
    return {"N": F(h * d, 2), "P": F(h, 2), "C": F(2 * d, 3)}[source]


def enumerate_products(alpha, beta):
    """Enumerate H,D, their transitions and independent old/new tool products."""
    positive = {s: F(0) for s in SOURCES}
    total = {s: F(0) for s in SOURCES}
    for h, d, r, t in product(SIGNS, repeat=4):
        prior = F(2 + h, 8)
        transition = (alpha if r < 0 else 1 - alpha) * (beta if t < 0 else 1 - beta)
        for s in SOURCES:
            old = channel(s, h, d)
            new = channel(s, h * r, d * t)
            for x, y in product(SIGNS, repeat=2):
                joint = prior * transition * (1 + x * old) * (1 + y * new) / 4
                total[s] += joint
                if x * y > 0:
                    positive[s] += joint
    if any(m != 1 for m in total.values()):
        raise ArithmeticError("invalid calibration mass")
    return {s: 2 * positive[s] - 1 for s in SOURCES}


def formula(alpha, beta):
    h, d = 1 - 2 * alpha, 1 - 2 * beta
    return {"N": F(1, 4) * h * d, "P": F(1, 4) * h, "C": F(4, 9) * d}


def encode(pair):
    return [str(v) for v in pair]


def profile(grid, sources):
    """A sign distribution is fully specified by its expectation."""
    groups = defaultdict(list)
    for pair, means in grid.items():
        groups[tuple(means[s] for s in sources)].append(pair)
    sizes = Counter(len(g) for g in groups.values())

    def unique(i):
        return sum(len(g) for g in groups.values() if len({pair[i] for pair in g}) == 1)

    witnesses = []
    for values, g in groups.items():
        if len(g) > 1:
            witnesses.append(
                {
                    "means": dict(zip(sources, encode(values), strict=True)),
                    "size": len(g),
                    "first": encode(g[0]),
                    "last": encode(g[-1]),
                }
            )

    # The number of distinguishable settings of one rate when the other is
    # fixed at one half explicitly tests loss of direction in the N channel.
    def conditioned(i):
        return len(
            {
                tuple(means[s] for s in sources)
                for pair, means in grid.items()
                if pair[i] == F(1, 2)
            }
        )

    return {
        "classes": len(groups),
        "unique_pairs": sizes[1],
        "unique_alpha": unique(0),
        "unique_beta": unique(1),
        "class_size_counts": {str(k): v for k, v in sizes.items()},
        "beta_classes_alpha_half": conditioned(0),
        "alpha_classes_beta_half": conditioned(1),
        "ambiguities": witnesses,
    }


def direction(mean, n):
    """Exact wrong-direction risk using fair tie splitting for a sign sample."""
    if n < 1 or not -1 <= mean <= 1:
        raise ValueError("invalid calibration count or expectation")
    p = F(1 + mean, 2)
    a, b = p.numerator, p.denominator - p.numerator
    den = p.denominator**n
    masses = [comb(n, k) * a**k * b ** (n - k) for k in range(n + 1)]
    if sum(masses) != den:
        raise ArithmeticError("invalid binomial masses")
    tie = F(masses[n // 2], den) if n % 2 == 0 else F(0)
    negative = F(sum(masses[: (n + 1) // 2]), den) + tie / 2
    error = negative if mean > 0 else 1 - negative if mean < 0 else None
    return {
        "truth": "below_half"
        if mean > 0
        else "above_half"
        if mean < 0
        else "no_direction",
        "error": str(error) if error is not None else None,
        "tie": str(tie),
        "predict_above_half": str(negative),
    }


def audit():
    grid = {}
    rows = []
    for alpha, beta in product(RATES, repeat=2):
        means = enumerate_products(alpha, beta)
        if means != formula(alpha, beta):
            raise ArithmeticError("product moment mismatch")
        grid[alpha, beta] = means
        rows.append(
            {
                "alpha": str(alpha),
                "beta": str(beta),
                "means": {s: str(v) for s, v in means.items()},
            }
        )
    subsets = {
        "".join(s) or "none": profile(grid, s)
        for k in range(len(SOURCES) + 1)
        for s in combinations(SOURCES, k)
    }
    risks = {}
    for s in "PC":
        risks[s] = {
            str(r): {str(n): direction(grid[r, r][s], n) for n in BLOCKS} for r in RATES
        }
    return {"grid": rows, "subsets": subsets, "direction": risks}


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True))
