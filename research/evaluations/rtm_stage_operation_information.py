"""Measure the remaining information in a read-only stage diagnostic under a known law."""

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import mean

from rtm_competing_relation_probes import fits
from rtm_evidence_information_audit import actual_prefix
from rtm_executed_route_provider import alternate, checked, payload
from rtm_executed_stage_information import AXIS_WEIGHTS
from rtm_learned_source_acquisition import seal
from rtm_partial_source_transfer import compatible, simulator_matches
from rtm_sparse_policy_transfer import TARGETS
from rtm_stage_operation_transfer import TRANSFORM
from rtm_workload_probe_transport import TRANSPORTS

NORMALIZER = 200**3
METHODS = ("mixed", "flipSameEvidence", "pairs", "events")
INFO = ("operator", "stageValues", "joint")
UNSEALED = {"labels", "connection", "transport", "parser", "semantics"}


def nominal_law(left, right, kind, anchor):
    for table in compatible({0: anchor}):
        matches = simulator_matches(left, right, kind, anchor, table)
        yield table, 183**matches * 17**(3 - matches)


def stage_values(before, axes, operator):
    transitions = []
    for _ in axes:
        after = 1 - before if operator == "flip" else int(operator == "restrict")
        transitions.append((before, after))
        before = after
    return tuple(transitions)


def conditioned_states(visible, target, attached, reached, action, outcome):
    detached = [[(table, (), NORMALIZER // 8) for table in compatible(visible[kind])] for kind in TARGETS]
    axes_to_try = (reached,) if attached else tuple(AXIS_WEIGHTS)
    for left, right in product(*(compatible(known) for known in visible[:2])):
        nominal = [tuple(nominal_law(left, right, kind, visible[kind][0])) for kind in TARGETS]
        for (operator, transform), axes in product(TRANSFORM.items(), axes_to_try):
            linked = [[(actual, stage_values(table[3], axes, operator), weight) for table, weight in options
                       if fits(actual := transform(table, axes), visible[kind])]
                      for kind, options in zip(TARGETS, nominal, strict=True)]
            for linked_witness in (0, 1):
                links = (attached, linked_witness) if target == TARGETS[0] else (linked_witness, attached)
                options = [linked[index] if use_link else detached[index] for index, use_link in enumerate(links)]
                for (a, seen_a, a_mass), (b, seen_b, b_mass) in product(*options):
                    bits = (*left, *right, *a, *b)
                    if bits[action] == outcome:
                        transitions = (seen_a, seen_b)[target - 2]
                        yield bits, operator, transitions, AXIS_WEIGHTS[axes] * a_mass * b_mass


def marginal(states, queries):
    weight = 0
    counts = [0] * len(queries)
    for bits, _, _, mass in states:
        weight += mass
        for index, point in enumerate(queries):
            counts[index] += mass * bits[point]
    assert weight > 0
    return weight, tuple(Fraction(count, weight) for count in counts)


def brier_risk(probabilities):
    return mean(p * (1 - p) for p in probabilities)


def value_of_information(states, key, queries, total, prior):
    partitions = defaultdict(list)
    for state in states:
        partitions[key(state)].append(state)
    weighted = [marginal(group, queries) for group in partitions.values()]
    assert sum(weight for weight, _ in weighted) == total
    expected = sum(Fraction(weight, total) * brier_risk(values) for weight, values in weighted)
    dispersion = sum(Fraction(weight, total) * mean((before - after)**2 for before, after in zip(prior, values, strict=True))
                     for weight, values in weighted)
    gain = brier_risk(prior) - expected
    assert gain == dispersion and gain >= 0
    return gain


def inspect(row, calibration):
    world, target = row["world"], row["target"]
    after_first = row["afterFirst"]
    receipt = after_first["receipt"]
    arguments = payload(world, target, 3, 0, f"trace-steps-first-stage-{world}")
    outcome, store = checked(receipt, arguments)
    axes = sorted(calibration[str(int(alternate(world)))][step] for step in receipt["executed_steps"])
    attached = int(store == row["sourceStore"])
    assert outcome == 0 and after_first["step"] == [attached, axes]
    assert attached or not axes
    assert not set(row["approvedNative"]).intersection(row["queries"])
    action = after_first["following"]["mixed"]
    assert action in row["approvedNative"]
    queries = row["queries"]
    states = list(conditioned_states(actual_prefix(row["initialRecords"]), target, attached,
                                     tuple(axes), action, row["afterSecond"]["mixed"]))
    total, optimal = marginal(states, queries)
    gains = {name: value_of_information(states, key, queries, total, optimal)
             for name, key in zip(INFO, (lambda state: state[1], lambda state: state[2], lambda state: state[1:3]), strict=True)}
    assert gains["joint"] >= max(gains["operator"], gains["stageValues"])
    if not attached:
        assert all(gain == 0 for gain in gains.values())
    excess = {name: mean((p - float(q))**2 for p, q in zip(row["forecasts"][name], optimal, strict=True)) for name in METHODS}
    return {"world": world, "attached": attached, "appliedStages": len(axes), "bayesBrier": float(brier_risk(optimal)),
            "excessBrier": excess, "additionalInformation": {key: float(value) for key, value in gains.items()}}


def audit_source(report, records):
    for name, later in (("initialCommitment", {"afterFirst"}), ("planCommitment", set())):
        removed = later | {"forecasts", "operatorPosterior", "afterSecond", "changedOnCorrection"}
        assert seal([{key: value for key, value in row.items() if key not in removed} for row in records]) == report[name]
    assert seal(records) == report["forecastCommitment"]
    counts = Counter()
    for row in records:
        followups = list(row["afterFirst"]["following"].values())
        for point in [row["first"]["ordinary"], *followups, row["afterFirst"]["following"]["mixed"]]:
            assert point in row["approvedNative"]
        assert row["afterFirst"]["following"]["ordinary"] != row["first"]["ordinary"]
        kinds = [event["descriptor"][:4].index(1) for event in row["initialRecords"]]
        kinds.extend([row["target"], row["first"]["ordinary"] // 4, *(point // 4 for point in followups),
                      row["afterFirst"]["following"]["mixed"] // 4, *(point // 4 for point in row["queries"])])
        counts.update(TRANSPORTS[(row["world"] + kind) % 2] for kind in kinds)
    assert counts == report["physicalTransportCalls"]
    assert sum(len(row["queries"]) for row in records) == report["heldRequests"]


def run(report, release):
    assert report["run"] == 497
    records = [{key: value for key, value in row.items() if key not in UNSEALED} for row in report["rows"]]
    audit_source(report, records)
    rows = [inspect(row, report["stageCalibration"]) for row in records]
    cohorts = {"all": rows, "attached": [r for r in rows if r["attached"]],
               "detached": [r for r in rows if not r["attached"]], "withSteps": [r for r in rows if r["appliedStages"]]}
    summary = {name: {"worlds": len(cases), "bayesBrier": mean(row["bayesBrier"] for row in cases),
                      "excessBrier": {method: mean(row["excessBrier"][method] for row in cases) for method in METHODS},
                      "additionalInformation": {key: mean(row["additionalInformation"][key] for row in cases) for key in INFO}}
               for name, cases in cohorts.items()}
    return {"run": 498, "releaseCommit": release, "sourceRelease": report["releaseCommit"],
            "sourceCommitment": report["forecastCommitment"], "summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(run(json.loads(args.report.read_text()), args.release_commit), sort_keys=True, indent=2))
