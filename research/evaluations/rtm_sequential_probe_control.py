"""Measure a bounded sequential reference control without simulated sampling."""

from collections import defaultdict
from fractions import Fraction
from functools import cache
import json

from rtm_probe_identifiability import blind_transcripts, minimum_reference_control

ACTIVE_REFERENCE = Fraction(757, 1024)
APPROVAL_ODDS = Fraction(100)
REJECTION_ODDS = Fraction(1, 20)
MAXIMUM_LABELS = 128


@cache
def qualification_decision(tested, agreements):
    likelihood = (2 * ACTIVE_REFERENCE) ** agreements * (2 * (1 - ACTIVE_REFERENCE)) ** (tested - agreements)
    if likelihood >= APPROVAL_ODDS:
        return True
    if likelihood <= REJECTION_ODDS or tested >= MAXIMUM_LABELS:
        return False
    return None


def outcomes(probability, cap, criteria):
    continuations = {0: Fraction(1)}
    approvals, rejections = defaultdict(Fraction), defaultdict(Fraction)
    for tested in range(1, cap + 1):
        states = defaultdict(Fraction)
        for votes, mass in continuations.items():
            states[votes + 1] += mass * probability
            states[votes] += mass * (1 - probability)
        continuations = {}
        for votes, mass in states.items():
            decision = criteria(tested, votes)
            if decision is True:
                approvals[tested] += mass
            elif decision is False or tested == cap:
                rejections[tested] += mass
            else:
                continuations[votes] = mass
    approved = sum(approvals.values())
    assert approved + sum(rejections.values()) == 1
    expected_labels = sum(count * mass for count, mass in (*approvals.items(), *rejections.items()))
    return {"passProbability": float(approved), "expectedLabeledPolicies": float(expected_labels),
            "expectedScreenedPolicies": float(2 * expected_labels), "expectedNativeCalls": float(8 * expected_labels),
            "terminatedAtCap": float(approvals[cap] + rejections[cap]),
            "labeledPoliciesSavedFraction": float(1 - expected_labels / 66)}


def main():
    _, agreements = blind_transcripts()
    reference = minimum_reference_control(agreements)
    sample, minimum = reference["labeledPolicies"], reference["minimumAgreement"]
    assert agreements["drift"] == ACTIVE_REFERENCE
    assert sample == 66 and minimum == 43

    def fixed(tested, votes):
        if tested == sample:
            return votes >= minimum
        return None

    def curtailed(tested, votes):
        if votes >= minimum:
            return True
        if tested - votes > sample - minimum:
            return False
        return None

    results = {}
    for panel, probability in agreements.items():
        results[panel] = {name: outcomes(probability, maximum, policy) for name, maximum, policy in (
            ("fixed", sample, fixed), ("curtailed", sample, curtailed), ("sequential", MAXIMUM_LABELS, qualification_decision))}
        assert results[panel]["fixed"]["passProbability"] == results[panel]["curtailed"]["passProbability"]
    quality_pass = (results["uninformative"]["sequential"]["passProbability"] <= .01 and
                    all(results[panel]["sequential"]["passProbability"] >= .95 for panel in ("familiar", "drift")))
    economy_pass = all(results[panel]["sequential"]["labeledPoliciesSavedFraction"] >= .20
                       for panel in ("familiar", "drift"))
    return {"run": 560, "maximumSequentialLabels": MAXIMUM_LABELS, "lowerOdds": str(REJECTION_ODDS), "upperOdds": str(APPROVAL_ODDS),
            "panels": results, "qualityPass": quality_pass, "costPass": economy_pass}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
