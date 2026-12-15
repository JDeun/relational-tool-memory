"""Audit the exact conditional loss and experiment budget for ordered stage evidence."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import mean

from rtm_competing_relation_probes import fits
from rtm_evidence_information_audit import actual_prefix
from rtm_executed_route_provider import alternate, checked, payload
from rtm_learned_source_acquisition import seal
from rtm_ordered_stage_transfer import AXIS_PRIOR, OPERATORS, layouts, transformed
from rtm_partial_source_transfer import compatible
from rtm_sparse_policy_transfer import TARGETS
from rtm_stage_operation_information import (
    NORMALIZER,
    brier_risk,
    marginal,
    nominal_law,
    value_of_information,
)
from rtm_stage_value_transfer import validate_transitions
from rtm_workload_probe_transport import TRANSPORTS

UNSEALED = {"labels", "connection", "transport", "parser", "semantics"}
READOUTS = ("ordered", "shared", "pairs", "events")


def exact_states(visible, target, attached, reached, transitions):
    detached = [[(table, NORMALIZER // 8) for table in compatible(visible[kind])] for kind in TARGETS]
    axes_options = (tuple(reached),) if attached else tuple(AXIS_PRIOR)
    support = Counter()
    for left, right in product(*(compatible(known) for known in visible[:2])):
        nominal = [tuple(nominal_law(left, right, kind, visible[kind][0])) for kind in TARGETS]
        for axes in axes_options:
            axis_mass = 3 if len(axes) == 3 else 1
            for layout in layouts(axes):
                common = len({operator for _, operator in layout}) == 1
                effect_mass = 120 // (2 * len(OPERATORS)) if common else 120 // (2 * (len(OPERATORS)**len(axes) - len(OPERATORS)))
                linked = []
                for kind, priors in zip(TARGETS, nominal, strict=True):
                    fitted = []
                    for table, weight in priors:
                        outcomes, trace = transformed(table, layout)
                        if fits(outcomes, visible[kind]) and (kind != target or trace == transitions):
                            fitted.append((outcomes, weight))
                    linked.append(fitted)
                for witness in (0, 1):
                    links = (attached, witness) if target == TARGETS[0] else (witness, attached)
                    first, second = [linked[i] if link else detached[i] for i, link in enumerate(links)]
                    for (a, mass_a), (b, mass_b) in product(first, second):
                        support[(*left, *right, *a, *b), layout, witness] += axis_mass * effect_mass * mass_a * mass_b
    return [(*state, mass) for state, mass in support.items()]


def audited_trace(row, calibration):
    world, target = row["world"], row["target"]
    evidence = row["afterFirst"]
    assert row["first"] == f"steps/{target}"
    args = payload(world, target, 3, 0, f"trace-steps-ordered-trace-{world}")
    rejected, store = checked(evidence["receipt"], args)
    mapping = calibration[str(int(alternate(world)))]
    transitions = tuple(validate_transitions(evidence["receipt"], mapping))
    attached = int(store == row["sourceStore"])
    reached = sorted(mapping[step] for step in evidence["receipt"]["executed_steps"])
    assert rejected == 0 and evidence["step"] == [attached, reached] and (attached or not reached)
    return target, attached, reached, transitions


def inspect(row, calibration):
    states = exact_states(actual_prefix(row["initialRecords"]), *audited_trace(row, calibration))
    queries = row["queries"]
    chosen = row["afterFirst"]["following"]
    actions = row["approvedNative"]
    total, distribution = marginal(states, queries)

    def gain(states, point, weight, prior):
        return value_of_information(states, lambda state: state[0][point], queries, weight, prior)

    before = {point: gain(states, point, total, distribution) for point in actions}
    optimum = min(actions, key=lambda point: (-before[point], point))
    final = [state for state in states if state[0][chosen] == row["afterSecond"]]
    weight, optimal = marginal(final, queries)
    next_gain = max((gain(final, point, weight, optimal) for point in actions if point != chosen), default=Fraction(0))
    operator_gain = value_of_information(final, lambda state: state[1], queries, weight, optimal)
    witness_gain = value_of_information(final, lambda state: state[2], queries, weight, optimal)
    if not row["afterFirst"]["step"][0]:
        assert before[chosen] == next_gain == operator_gain == witness_gain == 0

    return {"world": row["world"], "attached": bool(row["afterFirst"]["step"][0]), "sharedSupported": row["sharedSupported"],
            "conditionalBrier": float(brier_risk(optimal)), "plannedGain": float(before[chosen]),
            "bestAvailableGain": float(before[optimum]), "planWasOptimal": before[chosen] == before[optimum],
            "extraCallGain": float(next_gain), "operatorEvidenceGain": float(operator_gain), "witnessLineageGain": float(witness_gain),
            "excessBrier": {name: mean((p - float(q))**2 for p, q in zip(row["forecasts"][name], optimal, strict=True)) for name in READOUTS}}


def audit_source(artifact):
    rows = [{key: val for key, val in row.items() if key not in UNSEALED} for row in artifact["rows"]]
    later = {"afterSecond", "forecasts", "sharedSupported", "changedOnCorrection"}
    for name, unsealed in (("decisionCommitment", later | {"afterFirst"}), ("planCommitment", later), ("forecastCommitment", set())):
        assert seal([{key: value for key, value in row.items() if key not in unsealed} for row in rows]) == artifact[name]
    counts = Counter()
    for row in rows:
        action = row["afterFirst"]["following"]
        assert action in row["approvedNative"] and not set(row["approvedNative"]).intersection(row["queries"])
        kinds = [record["descriptor"][:4].index(1) for record in row["initialRecords"]]
        kinds.extend([row["target"], action // 4, action // 4, *(point // 4 for point in row["queries"])])
        counts.update(TRANSPORTS[(row["world"] + kind) % 2] for kind in kinds)
    assert counts == artifact["physicalTransportCalls"] and sum(len(row["queries"]) for row in rows) == artifact["heldRequests"]
    return rows


def run(artifact, release):
    assert artifact["run"] == 502
    records = audit_source(artifact)
    rows = [inspect(row, artifact["stageCalibration"]) for row in records]
    cohorts = {"all": rows, "attached": [row for row in rows if row["attached"]],
               "detached": [row for row in rows if not row["attached"]],
               "unsupportedByShared": [row for row in rows if not row["sharedSupported"]]}
    measures = ("conditionalBrier", "plannedGain", "bestAvailableGain", "extraCallGain", "operatorEvidenceGain", "witnessLineageGain")
    summary = {}
    for group, members in cohorts.items():
        summary[group] = {"worlds": len(members), "optimalPlans": sum(row["planWasOptimal"] for row in members),
                          **{measure: mean(row[measure] for row in members) for measure in measures},
                          "excessBrier": {name: mean(row["excessBrier"][name] for row in members) for name in READOUTS}}
    return {"run": 503, "releaseCommit": release, "sourceRelease": artifact["releaseCommit"],
            "sourceCommitment": artifact["forecastCommitment"], "summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(run(json.loads(args.report.read_text()), args.release_commit), sort_keys=True, indent=2))
