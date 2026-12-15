"""Replay signed requests to distinguish a threshold and two binary outcome tables."""

import argparse
import json
from pathlib import Path

from rtm_model.discovery import measurements
from rtm_model.request_condition import (
    PROFILE_COUNT,
    candidate_partitions,
    distinguishing_point,
    outcomes,
    version_space,
)


def decide(supports):
    zero, one = supports
    return None if zero and one else int(bool(one))


def replay(candidates, profiles, initial, observe, *, budget=None):
    evidence = initial.copy()
    actions = []
    while budget is None or len(actions) < budget:
        state = version_space(candidates, profiles, evidence)
        if not state:
            raise ValueError("The evidence does not fit a single request threshold with two outcome tables.")
        if budget is None:
            point = distinguishing_point(state, profiles, evidence.keys())
            if point is None:
                break
        else:
            point = min(profiles.keys() - evidence.keys(), default=None)
            if point is None:
                break
        receipt = observe(point)
        evidence[point] = receipt["outcome"]
        actions.append({"point": point, "compatibleAssignments": outcomes(state, profiles[point], point),
                        "receipt": receipt})
    return actions, version_space(candidates, profiles, evidence)


def evaluate(trial, counterexample):
    groups = trial["groups"]
    records = {row["point"]: row for group in groups.values() for row in group["rows"]}
    requests = {point: {field: value for field, value in measurements(row["request"]["payload"]) if field[0] == "value"}
                for point, row in records.items()}
    profiles = {point: row["profile"] for point, row in records.items()}
    candidates = tuple(candidate_partitions(requests))
    seeds = {profile: min(row["point"] for row in groups["knownCondition"]["rows"] if row["profile"] == profile)
             for profile in range(PROFILE_COUNT)}
    initial = {point: records[point]["actual"] for point in (*seeds.values(), counterexample)}
    assert initial[counterexample] != initial[seeds[profiles[counterexample]]]

    def observe(point):
        receipt = records[point]["receipt"]
        assert receipt["outcome"] == records[point]["actual"] and receipt["status"] == "completed"
        return receipt

    adaptive, state = replay(candidates, profiles, initial, observe)
    fixed, fixed_state = replay(candidates, profiles, initial, observe, budget=len(adaptive))
    used = initial.keys() | {action["point"] for action in (*adaptive, *fixed)}
    held = sorted(records.keys() - used)
    assert len(held) >= 12

    def score(space):
        predictions = {point: decide(outcomes(space, profiles[point], point)) for point in held}
        return {"predictions": predictions, "abstained": sum(p is None for p in predictions.values()),
                "incorrect": [point for point, outcome in predictions.items()
                              if outcome is not None and outcome != records[point]["actual"]]}

    selected = [{"field": condition.field, "threshold": condition.threshold, "assignments": count,
                 "tables": [sum(outcome << profile for profile, outcome in table.items()) for table in tables]}
                for condition, tables, count in state]
    return {"initial": initial, "candidateCount": len(candidates), "selected": selected,
            "adaptive": {"probes": adaptive, **score(state)}, "fixed": {"probes": fixed, **score(fixed_state)},
            "heldActual": {point: records[point]["actual"] for point in held}}


def verify_assignment_counts():
    field = ("value", "request")
    profiles = {point: point % PROFILE_COUNT for point in range(5 * PROFILE_COUNT)}
    fields = {point: {field: point // PROFILE_COUNT} for point in profiles}
    candidates = tuple(candidate_partitions(fields))
    checks = 0
    for left in (8, 60, 136, 188):
        seeds = {point: (left >> point) & 1 for point in range(PROFILE_COUNT)}
        for changed in range(PROFILE_COUNT):
            endpoint = 4 * PROFILE_COUNT + changed
            evidence = {**seeds, endpoint: 1 - seeds[changed]}
            tables = [(cut, right) for cut in range(1, 5) for right in range(1 << PROFILE_COUNT)
                      if (right >> changed) & 1 == evidence[endpoint]]
            state = version_space(candidates, profiles, evidence)
            for point, profile in profiles.items():
                ones = sum(((left if fields[point][field] < cut else right) >> profile) & 1 for cut, right in tables)
                assert outcomes(state, profile, point) == (len(tables) - ones, ones)
                checks += 1
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    archive = json.loads(parser.parse_args().archive.read_text())
    assert archive["run"] == 635
    suppliers = {role: evaluate(trial, archive["afterNewConditionEvidence"][role]["evidence"]["point"])
                 for role, trial in archive["challenged"].items()}
    accepted = all(len(scope["selected"]) == scope["selected"][0]["assignments"] == 1
                   and not scope["adaptive"]["incorrect"] and not scope["adaptive"]["abstained"]
                   for scope in suppliers.values())
    print(json.dumps({"run": 636, "sourceRun": 635, "accepted": accepted, "suppliers": suppliers,
                      "exactAssignmentCountChecks": verify_assignment_counts()}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
