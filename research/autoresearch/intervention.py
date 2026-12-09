"""Exact equal-acquisition-budget comparison for two indistinguishable mechanisms."""

import json
from fractions import Fraction as Q
from itertools import product

noise = Q(1, 16)
support = (0, 1, 2, 4)
prior = Q(1, 2)


def probability(x, mode, mechanism):
    effect = (x & 1) ^ (x >> 2 & 1) ^ int(x == 7 and mechanism)
    return 1 - noise if effect ^ mode else noise


def scored_support():
    for seen in product((0, 1), repeat=len(support)):
        mass = [prior, prior]
        for mode in (0, 1):
            for x, y in zip(support, seen):
                p = probability(x, mode, 0)
                mass[mode] *= p if y else 1 - p
        yield sum(mass), tuple(mass)


def probe_law(x):
    outcomes = []
    for _, mode_mass in scored_support():
        for y in (0, 1):
            probs = tuple(sum(m * (probability(x, mode, mech) if y else 1 - probability(x, mode, mech))
                              for mode, m in enumerate(mode_mass)) for mech in (0, 1))
            outcomes.append(probs)
    assert tuple(map(sum, zip(*outcomes))) == (1, 1)
    return outcomes


def evaluate(query, probes):
    test = [(mass, sum(m * probability(7, i, 0) for i, m in enumerate(modes)) / mass)
            for mass, modes in scored_support()]
    risk = Q(0)
    confidence = Q(0)
    for outcomes in product(probe_law(query), repeat=probes):
        evidence = [prior, prior]
        for outcome in outcomes:
            for model in (0, 1):
                evidence[model] *= outcome[model]
        mass = sum(evidence)
        p = evidence[0] / mass
        confidence += mass * max(p, 1 - p)
        for weight, y0 in test:
            y = p * y0 + (1 - p) * (1 - y0)
            risk += mass * weight * 2 * y * (1 - y)
    return {"calls": probes * (len(support) + 1), "brier": float(risk),
            "brierExact": str(risk), "mechanismAccuracy": float(confidence)}


seen = [evaluate(6, probes) for probes in range(3)]
targeted = [evaluate(7, probes) for probes in range(3)]
assert all(case["brierExact"] == "1/2" for case in seen)
assert targeted[0] == seen[0]
assert targeted[2]["brier"] < targeted[1]["brier"] < targeted[0]["brier"]
print(json.dumps({"seenQuery": seen, "distinguishingQuery": targeted}, indent=2))
