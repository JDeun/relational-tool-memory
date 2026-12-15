"""Exact development risk for an execution witness accompanying a route trace."""

import json
from fractions import Fraction as Q

import rtm_diagnostic_route_revalidation as prior

CALIBRATION = Q(7, 8)
COMMON = Q(3, 4)
WITNESS_SENSITIVITY = Q(7, 8)


def route_check(route_accuracy, witnessed, false_positive):
    hit = route_accuracy * (WITNESS_SENSITIVITY if witnessed else 1 - WITNESS_SENSITIVITY)
    miss = (1 - route_accuracy) * (false_positive if witnessed else 1 - false_positive)
    frequency = hit + miss
    # A challenge on the active route has accuracy 7/8. Off-route outcomes are independent.
    return frequency, Q(1, 2) + Q(3, 8) * hit / frequency


def witness_risk(route_accuracy, false_positive):
    risk = Q(0)
    for witnessed in (False, True):
        frequency, actual = route_check(route_accuracy, witnessed, false_positive)
        _, estimate = route_check(CALIBRATION, witnessed, false_positive)
        if estimate < COMMON:
            estimate = actual = COMMON
        risk += frequency * (actual * (1 - estimate) ** 2 + (1 - actual) * estimate ** 2)
    return Q(3, 4) * risk


def direct_risk():
    states, plans, table = prior.calibrated(True)
    first, follow = plans["greedy"]
    expected = Q(0)
    for values, outcome, weight in states:
        second = follow[values[first]]
        predicted = table[first, values[first], second, values[second]]
        expected += weight * (predicted - outcome) ** 2
    return Q(3, 4) * expected / prior.mass(states)


if __name__ == "__main__":
    baseline = direct_risk()
    report = {"directBrier": float(baseline), "witnessSensitivity": str(WITNESS_SENSITIVITY), "assumptions": []}
    for false_positive in (Q(1, 8), Q(1, 4)):
        for accuracy in (Q(7, 8), Q(3, 4), Q(5, 8), Q(3, 8), Q(1, 4)):
            risk = witness_risk(accuracy, false_positive)
            report["assumptions"].append({"routeAccuracy": str(accuracy), "witnessFalsePositive": str(false_positive),
                                          "brier": float(risk), "exactBrier": str(risk), "gain": float(baseline - risk)})
    print(json.dumps(report, sort_keys=True, indent=2))
