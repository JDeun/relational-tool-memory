"""Compute the exact two-read planning bound for the measured relation simulator."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
from statistics import mean

import numpy as np
from rtm_evidence_information_audit import (
    PHYSICAL_METERS,
    condition,
    physical_states,
    risk,
    risk_after_action,
)
from rtm_learned_source_acquisition import seal
from rtm_measured_relation_followup import METERS


def joint_counts(states, actions, queries):
    expanded = [(bits, meters, base * mass) for bits, base, family in states for meters, mass in PHYSICAL_METERS[family].items()]
    total = sum(mass for _, _, mass in expanded)
    assert total <= np.iinfo(np.int64).max
    mass = np.array([weight for _, _, weight in expanded], dtype=np.int64)
    actions = [action if isinstance(action, int) else 16 + METERS.index(action) for action in actions]
    inputs = np.array([(*bits, *meters) for bits, meters, _ in expanded], dtype=np.int64)
    flags = np.stack((1 - inputs[:, actions], inputs[:, actions]), axis=-1).reshape(len(expanded), -1)
    joint = (flags.T * mass) @ flags
    positives = [(flags.T * (mass * inputs[:, query])) @ flags for query in queries]
    return total, joint, positives


def weighted_branch(total, joint, positives, first, observed, second):
    left = 2 * first + observed
    expected = Fraction(0)
    for value in (0, 1):
        right = 2 * second + value
        size = int(joint[left, right])
        if size:
            numerator = sum(int(counts[left, right]) * (size - int(counts[left, right])) for counts in positives)
            expected += Fraction(numerator, size * total * len(positives))
    return expected


def inspect(row):
    states = physical_states(row["initial"])
    options = row["allowed"]
    queries = row["queries"]
    assert len(options) == len(set(options)) and not set(options).intersection(queries)
    choices = row["robustContinuation"]
    first = row["first"]["robust"]
    total, joint, positives = joint_counts(states, options, queries)
    exact_risks = [[{action: weighted_branch(total, joint, positives, index, outcome, other)
                     for other, action in enumerate(options) if action != root} for outcome in (0, 1)]
                   for index, root in enumerate(options)]
    optimum = min(sum(min(branch.values()) for branch in responses) for responses in exact_risks)
    selected = exact_risks[options.index(first)]
    committed = sum(loss[choice] for loss, choice in zip(selected, choices, strict=True))
    verified = Fraction(0)
    for outcome, action in enumerate(choices):
        reading = ((first, outcome),)
        subset = condition(states, reading)
        if subset:
            subtotal = sum(weight for _, weight, _ in subset)
            verified += Fraction(subtotal, total) * risk_after_action(states, reading, action, queries)
    assert verified == committed
    initial = risk(states, queries)
    assert 0 <= optimum <= committed <= initial
    return {"world": row["world"], "initialBrier": float(initial), "optimalTwoBrier": float(optimum),
            "recordedPlanBayesBrier": float(committed), "remainingPlanningGain": float(committed - optimum)}


def audit(report):
    assert report["run"] == 489
    omitted = {"afterFirst", "afterSecond", "forecasts", "changedOnCorrection", "evidenceClass", "labels", "group", "parser"}
    prospective = [{key: value for key, value in row.items() if key not in omitted} for row in report["rows"]]
    assert seal(prospective) == report["decisionCommitment"]
    results = [inspect(row) for row in prospective]
    aggregate = {key: mean(row[key] for row in results) for key in results[0] if key != "world"}
    return {"run": 491, "sourceRun": 489, "worlds": len(results), "summary": aggregate, "rows": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(json.loads(args.report.read_text())), sort_keys=True, indent=2))
