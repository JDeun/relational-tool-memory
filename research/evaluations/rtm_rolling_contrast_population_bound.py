"""Enumerate R525's population risk using the unknown group mixture."""

import json
from fractions import Fraction
from itertools import product
from math import prod

import rtm_rolling_contrast_probes as trial


def predictive_masses(components, pattern):
    masses = [0] * 16
    for weight, prior in components:
        likelihood = prod(
            sum(mass for mask, mass in enumerate(prior) if (trial.observed(mask, 0) ^ trial.observed(mask, axis)) == flip)
            for axis, flip in pattern
        )
        for mask, mass in enumerate(prior):
            masses[mask] += weight * likelihood * mass
    return masses


def brier(truth, forecast, cell):
    risk = Fraction()
    for outcome in (0, 1):
        visible = [(0, 0), (cell, outcome)]
        true_weights = trial.filter_masks(truth, visible)
        forecast_weights = trial.filter_masks(forecast, visible)
        q = Fraction(sum(mass for mask, mass in enumerate(true_weights) if trial.observed(mask, 3)), sum(true_weights))
        p = Fraction(sum(mass for mask, mass in enumerate(forecast_weights) if trial.observed(mask, 3)), sum(forecast_weights))
        risk += sum(true_weights) * (q * (1 - q) + (p - q) ** 2)
    return risk / sum(trial.filter_masks(truth, [(0, 0)]))


def population():
    # 192 stable, 192 mixed and 96 independent worlds with an unobserved group.
    held = [(3, trial.law(d, d, 32, 0)) for d in range(4)]
    held += [(1, trial.law(a, b, 18, 14)) for a, b in product(range(4), repeat=2) if a != b]
    held.append((6, trial.INDEPENDENT))
    pooled = trial.direct(())
    pooled_choice = trial.plan(pooled, 0, 0)["choose"]
    optimal_risk, history_risk, pooled_risk = Fraction(), Fraction(), Fraction()
    total = 0
    # Every prior is invariant to coordinate translation and outcome complement.
    # Anchor 00 and an accepted initial result suffice. The past only contributes
    # the changed axis and whether the paired outcomes differed.
    for pattern in product(product((1, 2), (0, 1)), repeat=4):
        truth = predictive_masses(held, pattern)
        history = predictive_masses(trial.DEVELOPMENT, pattern)
        history_choice = trial.plan(history, 0, 0)["choose"]
        mass = sum(truth)
        total += mass
        optimal_risk += mass * min(brier(truth, truth, cell) for cell in (1, 2))
        history_risk += mass * brier(truth, history, history_choice)
        pooled_risk += mass * brier(truth, pooled, pooled_choice)
    assert total == 30 * 80 * 160 ** 4
    return {"minimumBrier": float(optimal_risk / total), "directHistoryBrier": float(history_risk / total),
            "directPooledBrier": float(pooled_risk / total), "maxGainOverDirectHistory": float((history_risk - optimal_risk) / total)}


if __name__ == "__main__":
    print(json.dumps(population(), indent=2))
