"""Independent sparse layouts, fixed call budgets, and actual provider outcomes."""

import argparse
from collections import deque
from itertools import product
import json
from pathlib import Path
from random import Random

from rtm_model.discovery import Discovery, Evidence
from rtm_model.qwen import PersistentRTM
from rtm_schema_transports import http_endpoint, http_payload, mcp_endpoint, mcp_payload
from rtm_unlogged_conditions import brier


UNIVERSE = tuple(product(range(1, 7), range(1, 7), (False, True)))
SIZES, EPISODES, HELD, BUDGET = (8, 16, 32), 16, 18, 2
ANCHORS = ((1, 6, False), (6, 1, True))


def distance(grid, initial, targets, admitted):
    pending = deque((point, 0) for point in initial)
    visited = set(initial)
    while pending:
        point, steps = pending.popleft()
        if point in targets:
            return steps
        for next_point, values in enumerate(grid):
            if next_point in visited or next_point not in admitted:
                continue
            if sum(a != b for a, b in zip(grid[point], values, strict=True)) == 1:
                visited.add(next_point)
                pending.append((next_point, steps + 1))
    return None


def verify_step(memory, grid, starts, check):
    unseen = set(range(len(grid))) - starts
    targets = {i for i, value in enumerate(memory.agreements()) if i in unseen and value is None}
    best = distance(grid, starts, targets, unseen)
    remaining = distance(grid, {check.point}, targets, unseen)
    assert best is not None and remaining is not None and best == 1 + remaining
    assert best > 1 and check.anchor in starts
    excluded = memory.plan(allowed=unseen - {check.point})
    if excluded is not None:
        assert excluded.point != check.point


def probe(layout, points, initial, execute, allow_paths, planner=None):
    model = Discovery(points, bounded_forecast=True, allow_probe_paths=allow_paths)
    visited = set(initial)
    for index, label in initial.items():
        model.observe(f"seed-{index}", Evidence(index, label))
    paths = 0
    for step in range(BUDGET):
        check = model.plan() if planner is None else planner(model, visited, BUDGET - step)
        if check is None:
            break
        assert check.point not in visited and check.anchor in visited
        assert sum(a != b for a, b in zip(layout[check.point], layout[check.anchor], strict=True)) == 1
        if not check.discriminating:
            verify_step(model, layout, visited, check)
            paths += 1
        result = execute(check.point)
        if planner is None:
            model.record(f"probe-{check.point}", check, result)
        else:
            kind = "intervention" if check.discriminating else "observation"
            model.observe(f"probe-{check.point}", Evidence(check.point, result, kind))
        visited.add(check.point)
    return model, len(visited) - len(initial), paths


def evaluate_provider(name, provider, payload, decoder, experiment):
    groups = {}
    with provider() as (schema, execute, protocol):
        for size in SIZES:
            reports = {"episodes": EPISODES, "pathEpisodes": 0, "callCounts": [0, 0], "newPredictions": 0,
                       "unchangedPredictions": 0, "withdrawnOrChanged": 0, "incorrect": 0}
            reference, candidate, outcomes = [], [], []
            for episode in range(EPISODES):
                split = {451: "451/independent-layout", 453: "453/horizon-two", 454: "454/unlabeled-workload"}[experiment]
                rng = Random(f"rtm/{split}/{name}/{size}/{episode}")
                layout = [*ANCHORS, *rng.sample([entry for entry in UNIVERSE if entry not in ANCHORS], size - 2)]
                rng.shuffle(layout)
                seed_points = set(ANCHORS)
                seed_points.add(rng.choice([entry for entry in layout if entry not in seed_points]))
                held = rng.sample([entry for entry in UNIVERSE if entry not in layout], HELD)
                approved = [payload(*entry, "approved") for entry in layout]
                queries = [payload(*entry, "held") for entry in held]
                points = [schema.measure(body, context={}) for body in approved]
                held_points = [schema.measure(body, context={}) for body in queries]
                planner = None
                if experiment == 453:
                    from rtm_probe_lookahead import plan as planner
                elif experiment == 454:
                    from rtm_probe_workload import WorkloadPlanner
                    workload = rng.sample([entry for entry in UNIVERSE if entry not in layout and entry not in held], 12)
                    measured_workload = [schema.measure(payload(*entry, "workload"), context={}) for entry in workload]
                    planner = WorkloadPlanner(points, measured_workload)

                def perform(index):
                    return execute(approved[index])

                initial = {index: perform(index) for index, entry in enumerate(layout) if entry in seed_points}
                assert set(initial.values()) == {0, 1}
                baseline, old_calls, _ = probe(layout, points, initial, perform, planner is not None)
                proposed, new_calls, paths = probe(layout, points, initial, perform, True, planner)
                old = [baseline.forecast_new(point) for point in held_points]
                new = [proposed.forecast_new(point) for point in held_points]
                replay = Discovery(points, bounded_forecast=True)
                for identity, evidence in proposed.evidence:
                    replay.observe(identity, evidence)
                assert [replay.forecast_new(point) for point in held_points] == new
                changed = sum(a is not None and a != b for a, b in zip(old, new, strict=True))
                assert planner is not None or changed == 0
                reports["withdrawnOrChanged"] += changed
                truth = [execute(query) for query in queries]
                reports["incorrect"] += sum(p is not None and p != y for p, y in zip(new, truth, strict=True))
                reports["newPredictions"] += sum(a is None and b is not None for a, b in zip(old, new, strict=True))
                reports["unchangedPredictions"] += sum(a is not None and a == b for a, b in zip(old, new, strict=True))
                reports["pathEpisodes"] += int(paths != 0)
                reports["callCounts"][0] += old_calls
                reports["callCounts"][1] += new_calls
                reference.extend(None if value is None else decoder[value] for value in old)
                candidate.extend(None if value is None else decoder[value] for value in new)
                outcomes.extend(truth)
            groups[size] = {**reports, "baseline": brier(reference, outcomes), "candidate": brier(candidate, outcomes)}
    return {"protocol": protocol, "groups": groups}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lookahead", action="store_true")
    mode.add_argument("--unlabeled-workload", action="store_true")
    args = parser.parse_args()
    experiment = 453 if args.lookahead else 454 if args.unlabeled_workload else 451
    decoder = PersistentRTM.load(args.checkpoint, args.weights, scope="probe-path-holdout",
                                 warmup=False).decode_schema_outcomes()
    providers = {name: evaluate_provider(name, factory, payload, decoder, experiment) for name, factory, payload in
                 (("openapi", http_endpoint, http_payload), ("mcp", mcp_endpoint, mcp_payload))}
    valid = all(group["incorrect"] == 0 and group["candidate"]["brier"] <= group["baseline"]["brier"] + .005
                for provider in providers.values() for group in provider["groups"].values())
    if experiment != 451:
        valid = valid and all(sum(group["baseline"]["brier"] - group["candidate"]["brier"]
                                  for group in provider["groups"].values()) / len(SIZES) >= .025
                              for provider in providers.values())
    print(json.dumps({"run": experiment, "releaseCommit": args.release_commit, "accepted": valid,
                      "providers": providers, "approvedCustomerCases": 0}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
