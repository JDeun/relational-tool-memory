"""Compute how much actual executed-stage evidence identifies in the controlled provider."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import mean

from rtm_competing_relation_probes import fits, reverse_effects
from rtm_composed_measurement_relations import EXPANDED
from rtm_evidence_information_audit import actual_prefix
from rtm_learned_source_acquisition import seal
from rtm_partial_source_information import marginal_counts
from rtm_partial_source_transfer import compatible, simulator_matches
from rtm_sparse_policy_transfer import TARGETS

AXIS_WEIGHTS = {axes: (16, 4, 1, 1)[len(axes)] for axes in EXPANDED.values() if axes is not None}


def known_law_states(visible):
    states = []
    for left, right in product(*(compatible(evidence) for evidence in visible[:2])):
        nominal = []
        detached = []
        for kind in TARGETS:
            anchor = visible[kind][0]
            records = []
            for table in compatible({0: anchor}):
                matches = simulator_matches(left, right, kind, anchor, table)
                records.append((table, 183 ** matches * 17 ** (3 - matches)))
            nominal.append(records)
            detached.append([(table, 200 ** 3 // 8) for table in compatible(visible[kind])])
        for axes, axis_weight in AXIS_WEIGHTS.items():
            connected = [[(changed, mass) for table, mass in options if fits(changed := reverse_effects(table, axes), visible[kind])]
                         for kind, options in zip(TARGETS, nominal, strict=True)]
            for links in product((0, 1), repeat=2):
                first, second = [connected[i] if linked else detached[i] for i, linked in enumerate(links)]
                states.extend(((*left, *right, *a, *b), links, axes, axis_weight * a_mass * b_mass)
                              for (a, a_mass), (b, b_mass) in product(first, second))
    return states


def mass(states):
    return sum(weight for _, _, _, weight in states)


def risk(states, queries):
    total = mass(states)
    counts = marginal_counts([(bits, weight) for bits, _, _, weight in states], queries)
    return Fraction(sum(count * (total - count) for count in counts.values()), len(queries) * total ** 2)


def inspect(row):
    states = known_law_states(actual_prefix(row["initialRecords"]))
    target = row["target"] - 2
    assert row["first"]["steps"] == f"steps/{target + 2}"
    queries = row["queries"]
    first = row["afterFirst"]["steps"]
    attached, observed_axes = first["value"]
    route = [state for state in states if state[1][target] == attached]
    by_stage = defaultdict(list)
    for state in route:
        by_stage[state[2] if attached else ()].append(state)
    expected_ranked = sum(Fraction(mass(group), mass(route)) * risk(group, queries) for group in by_stage.values())
    route_risk = risk(route, queries)
    assert expected_ranked <= route_risk
    first_posterior = by_stage[tuple(observed_axes)]
    final = [state for state in first_posterior if state[0][first["following"]] == row["afterSecond"]["steps"]]
    counts = marginal_counts([(bits, weight) for bits, _, _, weight in final], queries)
    q = [value / mass(final) for value in counts.values()]
    errors = {method: mean((p - observed) ** 2 for p, observed in zip(row["forecasts"][method], q, strict=True))
              for method in ("steps", "pairs", "events")}
    return {"world": row["world"], "routeValue": attached, "routeOnlyConditionalBrier": float(route_risk),
            "expectedStageGain": float(route_risk - expected_ranked), "sameEvidenceBayesBrier": float(risk(final, queries)),
            "excessBrier": errors}


def run(report):
    assert report["run"] == 493 and report["accepted"]
    records = [{key: value for key, value in row.items() if key not in ("labels", "group", "parser")} for row in report["rows"]]
    assert seal(records) == report["forecastCommitment"]
    rows = [inspect(row) for row in records]
    cohorts = {"all": rows, "attached": [row for row in rows if row["routeValue"]],
               "detached": [row for row in rows if not row["routeValue"]]}
    return {"run": 494, "sourceRun": 493, "worlds": len(rows), "cohorts": {
        name: {"worlds": len(cases), "expectedStageGain": mean(row["expectedStageGain"] for row in cases),
               "sameEvidenceBayesBrier": mean(row["sameEvidenceBayesBrier"] for row in cases),
               "excessBrier": {method: mean(row["excessBrier"][method] for row in cases) for method in ("steps", "pairs", "events")}}
        for name, cases in cohorts.items()}, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(json.loads(args.report.read_text())), sort_keys=True, indent=2))
