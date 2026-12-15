"""Test transfer using a version-bound receipt from the executing tool path."""

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch
from rtm_competing_relation_probes import fits, reverse_effects
from rtm_composed_measurement_relations import EXPANDED, EXPANDED_PRIORS
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_executed_route_provider import (
    alternate,
    checked,
    dataset,
    declared,
    install,
    original,
    payload,
    resolve,
)
from rtm_learned_competing_readout import FROZEN, neural_nominal
from rtm_learned_source_acquisition import HistoricalPolicies, observation, seal
from rtm_measured_relation_conditions import witnessed_target
from rtm_partial_source_transfer import ARCHITECTURES, compatible, partial_world
from rtm_source_reading_plan import confidence_interval, predict, source_candidates
from rtm_sparse_policy_transfer import CELLS, DEVELOPMENT, TARGETS, restore_training
from rtm_two_step_policy_transfer import next_cells
from rtm_workload_probe_transport import API, ROUTE, TRANSPORTS

from rtm_service.versioned_execution import ToolProtocolError

CONTROLS = ("declared", "ordinary")
TRANSFORMS = tuple((axes, EXPANDED_PRIORS[family] / .8) for family, axes in EXPANDED.items() if axes is not None)


def capture_native(tools, counts, number, kind, cell, malformed, marker, version="route-1"):
    arguments = payload(number, kind, cell, malformed, marker)
    transport = TRANSPORTS[(number + kind) % 2]
    counts[transport] += 1
    return checked(tools[transport](arguments), arguments, version)


def add_scoped_states(states, nominal, visible, origin):
    detached = [[(bits, .125) for bits in compatible(visible[kind])] for kind in TARGETS]
    by_transform = {axes: [[(variant, mass) for bits, mass in alternatives
                           if fits(variant := reverse_effects(bits, axes), visible[kind])]
                          for kind, alternatives in zip(TARGETS, nominal, strict=True)] for axes, _ in TRANSFORMS}
    for links in product((0, 1), repeat=2):
        transforms = TRANSFORMS if any(links) else (((), 1.),)
        for axes, prior in transforms:
            first, second = [by_transform[axes][index] if linked else detached[index] for index, linked in enumerate(links)]
            for (a, weight_a), (b, weight_b) in product(first, second):
                states[(*origin, *a, *b), links] += .25 * prior * weight_a * weight_b


def direct_states(history, visible):
    states = defaultdict(float)
    for left, right in product(*(compatible(records) for records in visible[:2])):
        nominal = [history.distribution(kind, left, right, visible[kind][0]) for kind in TARGETS]
        add_scoped_states(states, nominal, visible, (*left, *right))
    return [(bits, links, mass) for (bits, links), mass in states.items()]


def branch(states, action, value):
    if isinstance(action, int):
        return [(bits, links, mass) for bits, links, mass in states if bits[action] == value]
    kind = int(action[-1]) - 2
    if action.startswith("declared/"):
        return [(bits, links, mass * (.8 if links[kind] == value else .2)) for bits, links, mass in states]
    return [(bits, links, mass) for bits, links, mass in states if links[kind] == value]


def total(states):
    return sum(mass for _, _, mass in states)


def forecast(states, queries):
    return predict([(bits, mass) for bits, _, mass in states], queries)


def loss(states, queries):
    return mean(p * (1 - p) for p in forecast(states, queries))


def action_loss(states, action, queries, then=()):
    branches = [branch(states, action, value) for value in (0, 1)]
    denominator = total(states)
    if then:
        return sum(total(group) / denominator * best(group, then, queries)[1] for group in branches if group)
    return sum(total(group) / denominator * loss(group, queries) for group in branches if group)


def best(states, actions, queries, *, following=()):
    values = [action_loss(states, action, queries, tuple(candidate for candidate in following if candidate != action)) for action in actions]
    index = min(range(len(actions)), key=lambda index: (round(values[index], 11), index))
    return actions[index], values[index]


def capture(tools, counts, history, number):
    shared = set()
    visible = [{} for _ in range(4)]
    observations = []
    _, support = original(number)
    for kind, cell, malformed in sorted(support):
        marker = f"initial-{number}-{kind}-{cell}-{malformed}"
        rejected, store = capture_native(tools, counts, number, kind, cell, malformed, marker)
        if kind < 2:
            assert store is not None
            shared.add(store)
        else:
            assert store is None
        if malformed:
            visible[kind][cell] = rejected
        observations.append(observation(marker, kind, cell, malformed, rejected))
    assert len(shared) == 1
    witness, target = witnessed_target(number)
    queries = [4 * target + cell for cell in CELLS if cell not in visible[target]]
    witness_calls = [4 * witness + cell for cell in next_cells(CELLS, set(visible[witness]))]
    native = sorted([*source_candidates(visible), *witness_calls])
    assert not set(native).intersection(queries)
    states = direct_states(history, visible)
    scopes = tuple(f"trace/{kind}" for kind in TARGETS)
    selected, _ = best(states, scopes, queries, following=native)
    ordinary, _ = best(states, native, queries, following=native)
    row = {"world": number, "target": target, "witness": witness, "queries": queries, "approvedNative": native,
           "sourceStore": shared.pop(), "initialRecords": [item.__dict__ for item in observations],
           "first": {"trace": selected, "fixed_trace": f"trace/{target}", "declared": "declared/" + selected[-1], "ordinary": ordinary}}
    return row, states, visible, observations


def run_action(db, tools, counts, row, action, marker):
    number = row["world"]
    if isinstance(action, int):
        rejected, store = capture_native(tools, counts, number, *divmod(action, 4), 1, marker)
        assert store is None
        return rejected, {}
    kind = int(action[-1])
    if action.startswith("declared/"):
        namespace = declared(db, number, kind)
        return int(namespace == row["sourceStore"]), {"declared_store": namespace}
    arguments = payload(number, kind, 0, 0, "trace-" + marker)
    transport = TRANSPORTS[(number + kind) % 2]
    counts[transport] += 1
    response = tools[transport](arguments)
    rejected, store = checked(response, arguments)
    assert rejected == 0 and store is not None
    return int(store == row["sourceStore"]), response


def after_first(db, tools, counts, row, states, visible, observations):
    plan = {}
    for method, action in row["first"].items():
        value, evidence = run_action(db, tools, counts, row, action, f"first-{row['world']}-{method}")
        conditioned = branch(states, action, value)
        other = [point for point in row["approvedNative"] if point != action]
        following, _ = best(conditioned, other, row["queries"])
        plan[method] = {"value": value, "evidence": evidence, "following": following}
    return {**row, "afterFirst": plan}, states, visible, observations


def neural_forecast(models, visible, observations, queries, first, reading, second, outcome):
    kind, cell = divmod(second, 4)
    known = [records.copy() for records in visible]
    known[kind][cell] = outcome
    records = (*observations, observation("follow-up", kind, cell, 1, outcome))
    output = {}
    for name, memory in models.items():
        nominal = neural_nominal(memory, records, known)
        states = defaultdict(float)
        add_scoped_states(states, nominal, known, (None,) * 8)
        output[name] = forecast(branch([(bits, links, mass) for (bits, links), mass in states.items()], first, reading), queries)
    return output


def finish(db, tools, counts, models, row, states, visible, observations):
    outcomes, forecasts = {}, {}
    number = row["world"]
    for method, step in row["afterFirst"].items():
        first, reading, action = row["first"][method], step["value"], step["following"]
        value, _ = run_action(db, tools, counts, row, action, f"second-{number}-{method}")
        outcomes[method] = value
        conditioned = branch(states, first, reading)
        queries = row["queries"]
        forecasts[method] = forecast(branch(conditioned, action, value), queries)
        if method == "trace":
            neural = neural_forecast(models, visible, observations, queries, first, reading, action, value)
            forecasts.update(neural)
            changed = forecast(branch(conditioned, action, 1 - value), queries) != forecasts[method]
            confirmed, _ = run_action(db, tools, counts, row, action, f"correction-{number}-{method}")
            assert confirmed == value and forecast(branch(conditioned, action, confirmed), queries) == forecasts[method]
            assert neural_forecast(models, visible, observations, queries, first, reading, action, confirmed) == neural
    return {**row, "afterSecond": outcomes, "forecasts": forecasts, "changedOnCorrection": changed}


def receipt_controls(db, tools, rows):
    counts = Counter()
    attempts = []
    for row in rows:
        number, kind = row["world"], row["target"]
        execute = tools[TRANSPORTS[(number + kind) % 2]]
        start = payload(number, kind, 0, 0, f"trace-control-before-{number}")
        response = execute(start)
        _, origin = checked(response, start)
        altered = {**start, "marker": f"trace-mismatched-{number}"}
        failures = 0
        for expected, version in ((altered, "route-1"), (start, "route-2")):
            try:
                checked(response, expected, version)
            except ToolProtocolError:
                failures += 1
        assert failures == 2
        new_origin, = db.execute("SELECT store FROM entries WHERE world = ? AND kind = ? AND cell = 0 AND store != ?",
                                 (number, kind, origin)).fetchone()
        db.execute("UPDATE routing SET executed = ?, version = 'route-2' WHERE world = ? AND kind = ?", (new_origin, number, kind))
        db.commit()
        _, fresh = capture_native(tools, counts, number, kind, 0, 0, f"trace-control-after-{number}", "route-2")
        db.execute("UPDATE routing SET executed = ?, version = 'route-3' WHERE world = ? AND kind = ?", (origin, number, kind))
        db.commit()
        _, restored = capture_native(tools, counts, number, kind, 0, 0, f"trace-control-restored-{number}", "route-3")
        assert fresh == new_origin != origin and restored == origin
        attempts.append({"world": number, "differentRequestAndOldVersionRejected": failures, "executedStoreChangedAndRestored": True})
    return attempts


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        errors = {name: mean((p - y) ** 2 for p, y in zip(values, row["labels"], strict=True))
                  for name, values in row["forecasts"].items()}
        transport = TRANSPORTS[(row["world"] + row["target"]) % 2]
        for key in ("all", row["group"], row["parser"], transport, f"target/{row['target']}"):
            groups[key].append(errors)
    scores = {name: {arm: mean(item[arm] for item in cohort) for arm in cohort[0]} for name, cohort in groups.items()}
    intervals = {arm: confidence_interval([item[arm] - item["trace"] for item in groups["all"]]) for arm in (*CONTROLS, "fixed_trace")}
    total_ = scores["all"]
    gates = {"sameBudgetGain": all(total_[name] - total_["trace"] >= .01 for name in CONTROLS),
             "boundedGroups": all(values["trace"] - values[name] <= .005 for key, values in scores.items()
                                  if key != "all" for name in CONTROLS),
             "pairedInterval": all(intervals[name][0] > 0 for name in CONTROLS)}
    neural = all(total_[control] - total_["pairs"] >= .01 for control in ("trace", "events"))
    return scores, intervals, gates, neural


def evaluate(release, weights):
    torch.set_num_threads(1)
    fixtures = dataset()
    counts = Counter()
    models, training = restore_training(weights, FROZEN, ARCHITECTURES)
    history = HistoricalPolicies([partial_world("development", number) for number in range(DEVELOPMENT)])
    with TemporaryDirectory() as directory:
        database = Path(directory) / "executed-routes.sqlite3"
        with closing(sqlite3.connect(database)) as db:
            install(db, fixtures)
            with (http_tool(partial(resolve, database), published=API, endpoint=ROUTE, structured=True) as http,
                  mcp_tool(__file__, arguments=(str(database),), structured=True) as mcp):
                tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
                first = [capture(tools, counts, history, number) for number in fixtures]
                selection_seal = seal([row for row, *_ in first])
                planned = [after_first(db, tools, counts, *items) for items in first]
                followup_seal = seal([row for row, *_ in planned])
                rows = [finish(db, tools, counts, models, *items) for items in planned]
                forecast_seal = seal(rows)
                for row in rows:
                    number = row["world"]
                    row["labels"] = [capture_native(tools, counts, number, *divmod(point, 4), 1, f"held-{number}-{point}")[0]
                                     for point in row["queries"]]
                    links = fixtures[number]
                    row["group"] = f"target-{links[row['target'] - 2]}-witness-{links[row['witness'] - 2]}"
                    row["parser"] = "alternate_parsers" if alternate(number) else "original_parsers"
                version_checks = receipt_controls(db, tools, rows[:16])
    scores, intervals, gates, neural = summarize(rows)
    assert sum(counts.values()) == sum(len(row["initialRecords"]) + len(row["labels"]) + 8 for row in rows)
    return {"run": 492, "releaseCommit": release, "weightSha256": training["weightSha256"], "worlds": len(rows),
            "heldRequests": sum(len(row["labels"]) for row in rows), "physicalTransportCalls": counts, "metadataReads": len(rows),
            "independentRechecks": len(rows), "versionControls": version_checks, "decisionCommitment": selection_seal,
            "followupCommitment": followup_seal, "forecastCommitment": forecast_seal, "scores": scores, "pairedIntervals": intervals,
            "gates": gates, "neuralGate": neural, "accepted": all(gates.values()), "rows": rows}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(resolve, Path(sys.argv[2])), name="Executed route provenance fixture", structured=True)
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--release-commit", required=True)
        parser.add_argument("--weights", type=Path, required=True)
        args = parser.parse_args()
        print(json.dumps(evaluate(args.release_commit, args.weights), sort_keys=True, separators=(",", ":")))
