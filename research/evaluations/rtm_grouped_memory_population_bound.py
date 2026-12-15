"""Exact unseen-condition Brier bound for the R524 generator and fixed R522 prior."""

import json
from fractions import Fraction
from pathlib import Path

from rtm_grouped_memory_training import FAMILIES, TOOLS, TRAIN_WEIGHT


def prior(weights):
    probabilities = [Fraction()] * 16
    for weight, family in zip(weights, FAMILIES, strict=True):
        for mask in family:
            probabilities[mask] = Fraction(weight, sum(weights) * len(family))
    return probabilities


def expected_errors(priors, counts):
    optimal, empirical_regret = Fraction(), Fraction()
    for weights, histogram in zip(priors, counts, strict=True):
        for held_bit in (1, 2, 4, 8):
            # Once the other three outcomes are known, only these two masks fit.
            for accept_mask in range(16):
                if accept_mask & held_bit:
                    continue
                reject_mask = accept_mask | held_bit
                mass = weights[accept_mask] + weights[reject_mask]
                exact = weights[reject_mask] / mass
                empirical = Fraction(
                    2 * histogram[reject_mask] + 1,
                    2 * (histogram[accept_mask] + histogram[reject_mask] + 1),
                )
                frequency = mass / (4 * len(TOOLS))
                optimal += frequency * exact * (1 - exact)
                empirical_regret += frequency * (empirical - exact) ** 2
    return {"minimumBrier": float(optimal), "empiricalBrier": float(optimal + empirical_regret),
            "maximumGainOverEmpirical": float(empirical_regret)}


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "models/r522/training.json"
    counts = json.loads(path.read_text())["histogram"]
    same = [prior(weights) for weights in TRAIN_WEIGHT]
    shifted = [prior([1] * len(FAMILIES)) for _ in TOOLS]
    mixed = [[(p + q) / 2 for p, q in zip(a, b, strict=True)] for a, b in zip(same, shifted, strict=True)]
    report = {name: expected_errors(priors, counts) for name, priors in (
        ("inFamily", same), ("shifted", shifted), ("mixedWithoutRegime", mixed),
    )}
    print(json.dumps(report, indent=2))
