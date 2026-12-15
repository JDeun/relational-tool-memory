"""Bound the benefit of one diagnostic when its reliability is unobserved."""

from fractions import Fraction
from itertools import product
import json
from math import comb, sqrt

import rtm_paired_route_acquisition as trial


def diagnostic_distribution(policy, outcomes):
    return sum(probability for mask, probability in enumerate(policy)
               if all(trial.third.bit(mask, point) == result for point, result in enumerate(outcomes)))


def blind_transcripts():
    diagnostic_counts = {}
    matches = {}
    for panel, label in enumerate(trial.PANELS):
        checks = []
        for values in product((0, 1), repeat=3):
            policy = trial.law(values, trial.RELIABILITY[panel], panel != 2)
            for candidate in product((0, 1), repeat=2):
                checks.append(diagnostic_distribution(policy, candidate))
        assert checks == [.25] * 32
        diagnostic_counts[label] = len(checks)
        # Screening selects the non-tied initial contrast, where diagnostic 0 is favored.
        policy = trial.law((0, 1, 0), trial.RELIABILITY[panel], panel != 2)
        match = sum(value for mask, value in enumerate(policy)
                    if trial.third.bit(mask, 0) == trial.third.bit(mask, 2))
        matches[label] = Fraction(match)
    return diagnostic_counts, matches


def cap(forecast_variance, maximum_null_regret):
    return .25 - forecast_variance + max(0., sqrt(forecast_variance) - sqrt(maximum_null_regret)) ** 2


def power_table(sample, probability):
    numerator, denominator = probability.numerator, probability.denominator
    tail = 0
    values = [Fraction(0)] * (sample + 1)
    for votes in range(sample, -1, -1):
        tail += comb(sample, votes) * numerator ** votes * (denominator - numerator) ** (sample - votes)
        values[votes] = Fraction(tail, denominator ** sample)
    return values


def minimum_reference_control(matches):
    for sample in range(1, 513):
        null = power_table(sample, matches["uninformative"])
        cuts = [cut for cut in range(1, sample + 1) if null[cut] <= Fraction(1, 100)]
        if not cuts:
            continue
        cut = cuts[0]
        weak = power_table(sample, matches["drift"])[cut]
        if weak >= Fraction(19, 20):
            strong = power_table(sample, matches["familiar"])[cut]
            return {"labeledPolicies": sample, "minimumAgreement": cut,
                    "passProbability": {key: float(value) for key, value in (
                        ("familiar", strong), ("drift", weak), ("uninformative", null[cut]))},
                    "expectedScreenedPolicies": 2 * sample, "expectedNativeCalls": 8 * sample}
    raise AssertionError("The control needs more than 512 labeled policies")


def main():
    transcripts, matches = blind_transcripts()
    maximum_null_regret = .005
    results = {}
    for label, bound in trial.preflight().items():
        adaptive = cap(.25 - bound["adaptiveBrier"], maximum_null_regret)
        fixed = cap(.25 - min(bound["fixedBrier"]), maximum_null_regret)
        results[label] = {"minimumAdaptiveBrier": adaptive, "minimumFixedBrier": fixed,
                          "gainOverCappedFixed": fixed - adaptive}
    report = {"run": 558, "equalTranscriptMasses": transcripts, "maximumNullRegret": maximum_null_regret,
              "riskUnderSharedCap": results, "referenceAgreement": {k: str(v) for k, v in matches.items()},
              "referenceControl": minimum_reference_control(matches)}
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
