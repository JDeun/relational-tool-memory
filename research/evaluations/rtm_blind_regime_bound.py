"""Compute the achievable improvement when diagnostic quality is hidden."""

from fractions import Fraction
from itertools import product
import json
from math import comb
from statistics import mean

import rtm_paired_route_acquisition as study
from rtm_probe_identifiability import blind_transcripts

CONTEXTS = tuple(product((0, 1), repeat=3))
REGIMES = tuple(study.PANELS)
RUN = 568


def regimes(initial):
    return tuple(tuple(Fraction(value) for value in study.law(initial, reliability, panel != 2))
                 for panel, reliability in enumerate(study.RELIABILITY))


def mix(rows, weights):
    return tuple(sum(value * weight for value, weight in zip(column, weights, strict=True))
                 for column in zip(*rows, strict=True))


def bayes_loss(distribution, actions):
    total = Fraction()
    for answer in product((0, 1), repeat=len(actions)):
        restricted = [(mask, mass) for mask, mass in enumerate(distribution)
                      if all(study.third.bit(mask, action) == value
                             for action, value in zip(actions, answer, strict=True))]
        mass = sum(weight for _, weight in restricted)
        if not mass:
            continue
        for target in (2, 3):
            positives = sum(weight for mask, weight in restricted if study.third.bit(mask, target))
            total += positives * (mass - positives) / (2 * mass)
    return total


def mean_minimum(laws):
    return mean(min(bayes_loss(law, (action,)) for action in (0, 1)) for law in laws)


def history_value(count, prior, observations, cases):
    total_loss, mass_sum = Fraction(), Fraction()
    for agreements in range(count + 1):
        weights = tuple(weight * prob ** agreements * (1 - prob) ** (count - agreements)
                        for weight, prob in zip(prior, observations, strict=True))
        combined = sum(weights)
        mass = comb(count, agreements) * combined
        conditional = tuple(weight / combined for weight in weights)
        risk = mean_minimum([mix(laws, conditional) for laws in cases])
        total_loss += mass * risk
        mass_sum += mass
    assert mass_sum == 1
    return total_loss


def decimal_record(value):
    return {"brier": float(value), "fraction": str(value)}


def main():
    equal = (Fraction(1, 3),) * len(REGIMES)
    panels = [regimes(initial) for initial in CONTEXTS]
    blind = [mix(panel, equal) for panel in panels]
    optimum = mean_minimum(blind)
    fixed = min(mean(bayes_loss(law, (action,)) for law in blind) for action in (0, 1))
    both = mean(bayes_loss(law, (0, 1)) for law in blind)
    fully_known = mean(mean_minimum(list(rows)) for rows in zip(*panels, strict=True))
    raw, invariant = study.fitted_direct()
    stats = {}
    for name, fitted, key in (("raw", raw, tuple), ("contrast", invariant, study.contrasts)):
        risk = mean(study.risk(law, fitted[key(values)], study.choose(fitted[key(values)]))
                    for law, values in zip(blind, CONTEXTS, strict=True))
        stats[name] = {"brier": risk, "maximumPossibleImprovement": risk - float(optimum)}
    _, accuracy = blind_transcripts()
    measurements = {}
    for count in (8, 16, 32, 66):
        risk = history_value(count, equal, tuple(accuracy[panel] for panel in REGIMES), panels)
        measurements[count] = {"brier": float(risk), "gainOverBlind": float(optimum - risk),
                               "expectedCallsWithEarlyScreen": 7 * count, "expectedCallsWithoutEarlyScreen": 8 * count}
    report = {"run": RUN, "blindAdaptiveOne": decimal_record(optimum), "blindFixedOne": decimal_record(fixed),
              "blindTwo": decimal_record(both), "regimeKnownOne": decimal_record(fully_known),
              "exactGainFromKnownRegime": float(optimum - fully_known),
              "baseline": stats, "referenceMeasurement": measurements}
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
