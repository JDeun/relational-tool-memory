"""R6324. Selective revalidation at a common exact false-switch rate."""

from fractions import Fraction
from math import comb

import numpy as np
import rtm_repair_fifth_depend as dep

REG = "70a525a8e784c87458b1cf4e9d0a65ca0675c219"
io = dep.io
PINS = dep.PINS
DEST = dep.policy.file(6324, "switch")
RATES = np.r_[dep.JOINT, 1 / 32, 5 / 64, 7 / 64, 15 / 128]
N = 32


def multinomial(q):
    rate = Fraction(float(q))
    p = (Fraction(3, 8) + rate, Fraction(5, 8) - 2 * rate, rate)
    return {
        (i, N - i - k, k): comb(N, k)
        * comb(N - k, i)
        * p[0] ** i
        * p[1] ** (N - i - k)
        * p[2] ** k
        for k in range(N + 1)
        for i in range(N + 1 - k)
    }


def rejection(groups, null, budget=Fraction(1, 20)):
    if (
        len(groups) != len(null)
        or not 0 <= budget <= 1
        or sum(null) != 1
        or min(null) <= 0
    ):
        raise ValueError("Invalid null or test size")
    ordered = sorted(range(len(null)), key=lambda j: groups[j], reverse=True)
    result = [Fraction(0)] * len(null)
    while budget > 0:
        top = groups[ordered[0]]
        tied = [j for j in ordered if groups[j] == top]
        ordered = ordered[len(tied) :]
        weight = sum(null[j] for j in tied)
        fraction = min(Fraction(1), budget / weight)
        for j in tied:
            result[j] = fraction
        budget -= fraction * weight
    return result


def report():
    distributions = [multinomial(q) for q in RATES]
    counts = list(distributions[1])
    null = list(distributions[1].values())
    ratio = [distributions[3][c] / p for c, p in zip(counts, null, strict=True)]
    # The likelihood ratio for the binomial count is increasing in k.
    tests = [rejection([c[2] for c in counts], null), rejection(ratio, null)]
    prob = []
    for test in tests:
        rates = [
            sum(d[c] * r for c, r in zip(counts, test, strict=True))
            for d in distributions
        ]
        if rates[1] != Fraction(1, 20):
            raise ValueError("False-switch mismatch")
        prob.append(rates)
    return {
        "run": 6324,
        "registration": REG,
        "n": N,
        "size": "1/20",
        "rules": ["bothOnly", "fullCounts"],
        "layout": "Observed counts for zero, one and two changes. Conditional switch probability per count vector. Exact integrated switching by rule and rate, converted to float only for storage.",
    }, {
        "counts": np.asarray(counts),
        "conditional": np.asarray(tests, float),
        "probability": np.asarray(prob, float),
        "rates": RATES,
        "weights": np.array([list(d.values()) for d in distributions], float),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
