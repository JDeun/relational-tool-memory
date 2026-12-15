"""Audit the exact value of missing role evidence on the R505 intervention seal."""

import argparse
import json
from functools import cache
from itertools import product
from pathlib import Path
from statistics import mean

from rtm_evidence_information_audit import actual_prefix
from rtm_joint_role_training import ALL, KNOWN, source_effects
from rtm_joint_role_transfer import audit
from rtm_partial_source_transfer import compatible
from rtm_sparse_policy_transfer import TARGETS, effects
from rtm_stage_operation_information import (
    NORMALIZER,
    brier_risk,
    marginal,
    value_of_information,
)


@cache
def nominal(sources, role, kind, anchor, evidence):
    reference = source_effects(sources, kind, anchor)
    expected = tuple(reference[index] for index in role)
    result = []
    for bits in compatible(dict(evidence)):
        matches = sum(bit == want for bit, want in zip(effects(bits), expected, strict=True))
        result.append((bits, 183**matches * 17**(3 - matches)))
    return result


def conditional_states(visible, target, attached, *, known_mixture=True):
    detached = [[(bits, NORMALIZER // 8) for bits in compatible(visible[kind])] for kind in TARGETS]
    for sources in product(*(compatible(records) for records in visible[:2])):
        for role in ALL:
            linked = [nominal(sources, role, kind, visible[kind][0], tuple(sorted(visible[kind].items()))) for kind in TARGETS]
            role_mass = 1 if not known_mixture or role in KNOWN else 2
            for witness in (0, 1):
                active = (attached, witness) if target == TARGETS[0] else (witness, attached)
                first, second = [linked[i] if use_link else detached[i] for i, use_link in enumerate(active)]
                for (a, wa), (b, wb) in product(first, second):
                    yield (*sources[0], *sources[1], *a, *b), role, witness, wa * wb * role_mass


def inspect(row):
    first = row["afterFirst"]
    attached, action = first["attached"], first["following"]
    states = list(conditional_states(actual_prefix(row["initialRecords"]), row["target"], attached))
    queries = row["queries"]
    total, initial = marginal(states, queries)
    actions = row["approvedNative"]

    def tool_value(states, point, total, prior):
        return value_of_information(states, lambda state: state[0][point], queries, total, prior)

    def role_values(states, total, prior):
        return [value_of_information(states, lambda state: state[1][axis], queries, total, prior) for axis in range(3)]

    ordinary = {point: tool_value(states, point, total, initial) for point in actions}
    reading = role_values(states, total, initial)
    expected_gain = max(max(ordinary.values()), max(reading)) - max(ordinary.values())
    final = [state for state in states if state[0][action] == row["afterSecond"]]
    weight, optimum = marginal(final, queries)
    extra_ordinary = max((tool_value(final, point, weight, optimum) for point in actions if point != action), default=0)
    extra_role = max(role_values(final, weight, optimum))
    full_role = value_of_information(final, lambda state: state[1], queries, weight, optimum)
    assert full_role >= extra_role
    if not attached:
        assert max(ordinary.values()) == max(reading) == extra_ordinary == full_role == 0
    return {"world": row["world"], "attached": bool(attached), "conditionalBrier": float(brier_risk(optimum)),
            "plannedGain": float(ordinary[action]), "bestOrdinary": float(max(ordinary.values())), "bestRoleRead": float(max(reading)),
            "replaceOrdinaryWithRoleGain": float(expected_gain), "oneMoreOrdinary": float(extra_ordinary),
            "oneMoreRoleRead": float(extra_role), "fullRoleEvidence": float(full_role),
            "excessBrier": {name: mean((p - float(q))**2 for p, q in zip(forecast, optimum, strict=True))
                            for name, forecast in row["forecasts"].items()}}


def run(artifact, commit):
    audit(artifact)
    rows = [inspect(row) for row in artifact["rows"]]
    groups = {"all": rows, "attached": [row for row in rows if row["attached"]],
              "detached": [row for row in rows if not row["attached"]]}
    measures = ("conditionalBrier", "plannedGain", "bestOrdinary", "bestRoleRead", "replaceOrdinaryWithRoleGain",
                "oneMoreOrdinary", "oneMoreRoleRead", "fullRoleEvidence")
    summary = {name: {"worlds": len(cohort), **{measure: mean(row[measure] for row in cohort) for measure in measures},
                      "excessBrier": {method: mean(row["excessBrier"][method] for row in cohort)
                                      for method in cohort[0]["excessBrier"]}} for name, cohort in groups.items()}
    return {"run": 506, "releaseCommit": commit, "sourceRelease": artifact["releaseCommit"],
            "sourceCommitment": artifact["forecastCommitment"], "summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(run(json.loads(args.report.read_text()), args.release_commit), indent=2, sort_keys=True))
