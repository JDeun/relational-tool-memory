"""Replay approved execution outcomes to compare which boundary to retest."""

import argparse
import json
from pathlib import Path

import rtm_schema_joint_readout as supplier
from rtm_schema_context_condition import TRIALS

from rtm_model.request_condition import (
    Candidate,
    candidate_partitions,
    distinguishing_point,
    outcomes,
    version_space,
)


def contrast_first(state, profiles, observed):
    scores = {}
    for point in sorted(profiles.keys() - observed):
        profile = profiles[point]
        known = [0, 0]
        for candidate, tables, _ in state:
            value = tables[candidate.partitions[point]].get(profile)
            if value is not None:
                known[value] += 1
        remaining = min(outcomes(state, profile, point))
        if remaining:
            scores[point] = (min(known), remaining)
    return max(scores, key=scores.__getitem__) if scores else None


def approved_grid(role):
    (case, rows, _), schema = supplier.declaration(role, cube=True, replicas=8, context_condition=True)
    fields, profiles = {}, {}
    labels = supplier.CUBE_ALIASES[role]
    bit_order = sorted(supplier.CUBE_CHANNELS[role], reverse=True)
    for point, row in enumerate(rows):
        if not row["bad"]:
            continue
        measurements = schema.measure(case["points"][point]["payload"], context=case["points"][point]["context"])
        fields[point] = {field: value for field, value in measurements.items()
                         if field[:2] in (("value", "request"), ("value", "context"))}
        readings = dict(zip(reversed(supplier.CUBE_CHANNELS[role]),
                            (labels.index(row["profile"]) >> bit & 1 for bit in range(3)), strict=True))
        profiles[point] = sum(readings[name] << bit for bit, name in enumerate(bit_order))
    candidates = (Candidate(None, None, dict.fromkeys(profiles, 0)), *candidate_partitions(fields))
    return rows, profiles, candidates


def identify(select, candidates, profiles, initial, actuals):
    evidence, probes = initial.copy(), []
    while True:
        state = version_space(candidates, profiles, evidence)
        assert state, evidence
        if len(state) == 1 and state[0][2] == 1:
            winner, tables, _ = state[0]
            assert all(tables[winner.partitions[point]][profiles[point]] == actual for point, actual in actuals.items())
            return {"field": winner.field, "threshold": winner.threshold, "probes": probes}
        point = select(state, profiles, evidence.keys())
        assert point is not None and point not in evidence, (evidence, state)
        evidence[point] = actuals[point]
        probes.append(point)


def compare(candidates, profiles, initial, actuals, field, cut):
    methods = {"original": distinguishing_point, "contrastFirst": contrast_first}
    trials = {name: identify(select, candidates, profiles, initial, actuals) for name, select in methods.items()}
    assert all(trial["field"] == field and trial["threshold"] == cut for trial in trials.values())
    return trials


def physical(role, result):
    _, profiles, candidates = approved_grid(role)
    initial = {int(point): outcome for point, outcome in result["initial"].items()}
    adaptive = {step["event"]["point"]: step["event"]["rejected"] for step in result["probes"]}
    fixed = {step["point"]: step["receipt"]["outcome"] for step in result["fixedProbes"]}
    assert all(adaptive[point] == fixed[point] for point in adaptive.keys() & fixed.keys())
    actuals = {**initial, **adaptive, **fixed, **{int(point): outcome for point, outcome in result["actuals"].items()}}
    assert actuals.keys() == profiles.keys()
    target = result["correction"]["target"]["point"]
    recovery = {point: outcome for point, outcome in {**initial, **adaptive}.items() if point != target}
    field = ("value", "context", *supplier.CONTEXT_PATHS[role])
    cut = TRIALS[role][1]
    return {"initial": compare(candidates, profiles, initial, actuals, field, cut),
            "afterWithdrawal": compare(candidates, profiles, recovery, actuals, field, cut),
            "withdrawnPoint": target, "recordedProductRecoveryCalls": len(result["correction"]["recovery"])}


def sweep(role):
    rows, profiles, candidates = approved_grid(role)
    field = ("value", "context", *supplier.CONTEXT_PATHS[role])
    base = TRIALS[role][0]
    labels = supplier.CUBE_ALIASES[role]
    totals = {name: {"initial": 0, "afterWithdrawal": 0} for name in ("original", "contrastFirst")}
    for cut in range(2, 7):
        for changed in range(8):
            actuals = {point: ((base >> labels.index(rows[point]["profile"])) & 1)
                       ^ int(rows[point]["batch"] >= cut and rows[point]["profile"] == labels[changed]) for point in profiles}
            initial = {point: outcome for point, outcome in actuals.items() if rows[point]["batch"] == 0}
            first = compare(candidates, profiles, initial, actuals, field, cut)
            target = next(point for point in profiles if rows[point]["batch"] == cut and rows[point]["profile"] == labels[changed])
            original_attempts = first["original"]["probes"]
            assert target in original_attempts
            recovery = {**initial, **{point: actuals[point] for point in original_attempts if point != target}}
            after = compare(candidates, profiles, recovery, actuals, field, cut)
            for name, counts in totals.items():
                counts["initial"] += len(first[name]["probes"])
                counts["afterWithdrawal"] += len(after[name]["probes"])
    return {"policies": 40, "totalCalls": totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--release", required=True)
    args = parser.parse_args()
    source = json.loads(args.archive.read_text())
    assert source["run"] == 643
    measured = {role: physical(role, result) for role, result in source["suppliers"].items()}
    models = {role: sweep(role) for role in TRIALS}
    print(json.dumps({"run": 644, "sourceRun": 643, "release": args.release, "replay": measured,
                      "exactPolicySweep": models}, indent=2, sort_keys=True))
