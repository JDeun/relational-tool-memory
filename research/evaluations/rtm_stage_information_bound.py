"""Compute the Brier limits of two kinds of stage evidence from sealed support."""

import argparse
import gzip
import json
from functools import cache
from pathlib import Path
from statistics import mean

import numpy as np
import rtm_clean_input_admission as memory
import rtm_stage_cause_diagnostic as native

RUN = 591


def pooled_prior():
    weights = np.zeros(len(memory.WORDS))
    for name in memory.COHORTS:
        support = memory.structure()[name]["held"]
        weights[list(support)] = 1 / (len(memory.COHORTS) * len(support))
    assert np.isclose(weights.sum(), 1.)
    return weights


def risk(weights, query):
    expectation = float(weights @ native.PARSER[:, query])
    return expectation * (1 - expectation)


def branches(weights, values):
    options = []
    for observed in np.unique(values[weights > 0]):
        inside = weights * (values == observed)
        mass = float(inside.sum())
        options.append((mass, inside / mass))
    assert abs(sum(weight for weight, _ in options) - 1.) < 1e-12
    return options


def expected_risk(weights, observations, query):
    return sum(mass * risk(state, query) for mass, state in branches(weights, observations))


def witness_risk(weights, point, query):
    return expected_risk(weights, native.PARSER[:, point], query)


def best_witness(weights, query):
    return min(witness_risk(weights, point, query) for point in range(4) if point != query)


@cache
def analyze_support(ordinary, query, fixed, selected):
    weights = native.posterior(pooled_prior(), ordinary)
    assert weights is not None
    admission = memory.WORDS & 15
    stages = branches(weights, admission)
    before = risk(weights, query)
    stage_risk = sum(mass * risk(state, query) for mass, state in stages)
    optimal_risk = best_witness(weights, query)
    both_risk = sum(mass * best_witness(state, query) for mass, state in stages)
    assert both_risk <= min(stage_risk, optimal_risk) + 1e-12
    assert max(stage_risk, optimal_risk) <= before + 1e-12
    return {"baseRisk": before, "fixedRisk": witness_risk(weights, fixed, query),
            "selectedRisk": witness_risk(weights, selected, query), "bestDiagnosisRisk": optimal_risk,
            "existingStagesRisk": stage_risk, "existingStagesPlusBestDiagnosisRisk": both_risk}


def summarize(rows):
    report = {}
    for group in ("all", *memory.COHORTS):
        cohort = [row for row in rows if group in ("all", row["cohort"])]
        averages = {key: mean(row[key] for row in cohort) for key in rows[0] if key.endswith("Risk")}
        report[group] = {"policies": len(cohort), **averages,
                         "existingStagesGain": averages["baseRisk"] - averages["existingStagesRisk"],
                         "bestDiagnosisGain": averages["baseRisk"] - averages["bestDiagnosisRisk"],
                         "remainingDiagnosisGainFromExistingStages": (averages["existingStagesRisk"]
                                                                       - averages["existingStagesPlusBestDiagnosisRisk"])}
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with gzip.open(args.archive, "rt", encoding="utf-8") as handle:
        experiment = json.load(handle)
    assert experiment["run"] == native.RUN
    rows = [{"episode": row["episode"], "cohort": row["cohort"], **analyze_support(
        tuple(packet["rejected"] for packet in row["initial"]), row["query"], row["fixed"], row["picked"])}
            for row in experiment["rows"]]
    print(json.dumps({"run": RUN, "evidenceRelease": experiment["release"], "evidenceSeal": experiment["forecastSeal"],
                      "summary": summarize(rows)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
