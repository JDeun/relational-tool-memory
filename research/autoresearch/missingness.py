"""Score one fixed missing-label likelihood under observed and shifted mechanisms."""

import json
from fractions import Fraction as Q
from itertools import product

noise = Q(1, 16)
asymmetric = (Q(1, 16), Q(1, 4))
uniform = (Q(5, 32), Q(5, 32))
support = (0, 1, 2, 4)


def p_one(x, mode, pair):
    a, b, c = x & 1, x >> 1 & 1, x >> 2 & 1
    effect = a ^ c ^ (pair & a & b)
    return 1 - noise if effect ^ mode else noise


def joint(evidence, rates, pair):
    result = [Q(1, 2), Q(1, 2)]
    for mode in (0, 1):
        for x, observed in zip(support, evidence):
            p = p_one(x, mode, pair)
            terms = ((1 - p) * (1 - rates[0]), p * (1 - rates[1]),
                     (1 - p) * rates[0] + p * rates[1])
            result[mode] *= terms[observed]
    return result


def average_outcome(evidence, rates, pair):
    weights = joint(evidence, rates, pair)
    mass = sum(weights)
    p = sum(weight * p_one(7, mode, pair) for mode, weight in enumerate(weights)) / mass
    return mass, p


rates_by_environment = {"matching": asymmetric, "uniform": uniform, "reversed": asymmetric[::-1]}
summary = {}
for label, rates in rates_by_environment.items():
    accumulated = {"ignoreMissing": Q(0), "useFixedLikelihood": Q(0), "knownLikelihoodOracle": Q(0)}
    for pair in (0, 1):
        total_mass = Q(0)
        for evidence in product((0, 1, 2), repeat=len(support)):
            mass, truth = average_outcome(evidence, rates, pair)
            total_mass += mass
            for key, assumption in (("ignoreMissing", uniform), ("useFixedLikelihood", asymmetric),
                                    ("knownLikelihoodOracle", rates)):
                _, guess = average_outcome(evidence, assumption, pair)
                accumulated[key] += mass * (truth * (1 - guess) ** 2 + (1 - truth) * guess ** 2)
        assert total_mass == 1
    assert accumulated["knownLikelihoodOracle"] <= min(accumulated.values())
    summary[label] = {key: float(value) for key, value in accumulated.items()}
    summary[label]["fixedGain"] = float(accumulated["ignoreMissing"] - accumulated["useFixedLikelihood"])
assert summary["matching"]["fixedGain"] > 0
assert summary["uniform"]["fixedGain"] < 0
assert summary["reversed"]["fixedGain"] < 0
print(json.dumps(summary, indent=2))
