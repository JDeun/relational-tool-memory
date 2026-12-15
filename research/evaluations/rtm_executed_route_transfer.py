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
STAGE_CONTROLS = (*CONTROLS, "fixed_trace", "trace")
TRANSFORMS = tuple((axes, EXPANDED_PRIORS[family] / .8) for family, axes in EXPANDED.items() if axes is not None)


def capture_native(tools, counts, number, kind, cell, malformed, marker, version="route-1"):
    arguments = payload(number, kind, cell, malformed, marker)
    transport = TRANSPORTS[(number + kind) % 2]
    counts[transport] += 1
    return checked(tools[transport](arguments), arguments, version)


def add_scoped_states(states, nominal, visible, origin, *, retain_axes=False, transform=reverse_effects):
    detached = [[(bits, .125) for bits in compatible(visible[kind])] for kind in TARGETS]
    by_transform = {axes: [[(variant, mass) for bits, mass in alternatives
                           if fits(variant := transform(bits, axes), visible[kind])]
                          for kind, alternatives in zip(TARGETS, nominal, strict=True)] for axes, _ in TRANSFORMS}
    for links in product((0, 1), repeat=2):
        transforms = TRANSFORMS if any(links) else (((), 1.),)
        for axes, prior in transforms:
            first, second = [by_transform[axes][index] if linked else detached[index] for index, linked in enumerate(links)]
            signature = (*links, axes) if retain_axes else links
            for (a, weight_a), (b, weight_b) in product(first, second):
                states[(*origin, *a, *b), signature] += .25 * prior * weight_a * weight_b


def filter_nominal(nominal, predicate):
    return [[(bits, mass) for bits, mass in alternatives if predicate(kind, bits)]
            for kind, alternatives in zip(TARGETS, nominal, strict=True)]


def direct_states(history, visible, *, retain_axes=False, transform=reverse_effects, nominal_filter=None):
    states = defaultdict(float)
    for left, right in product(*(compatible(records) for records in visible[:2])):
        nominal = [history.distribution(kind, left, right, visible[kind][0]) for kind in TARGETS]
        if nominal_filter is not None:
            nominal = filter_nominal(nominal, nominal_filter)
        add_scoped_states(states, nominal, visible, (*left, *right), retain_axes=retain_axes, transform=transform)
    return [(bits, links, mass) for (bits, links), mass in states.items()]


def branch(states, action, value):
    if isinstance(action, int):
        return [(bits, links, mass) for bits, links, mass in states if bits[action] == value]
    kind = int(action[-1]) - 2
    if action.startswith("steps/"):
        attached, axes = value
        return [(bits, links, mass) for bits, links, mass in states if links[kind] == attached and (not attached or links[2] == tuple(axes))]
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


def capture(tools, counts, history, number, *, with_stages=False, target_pair=None):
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
    witness, target = witnessed_target(number) if target_pair is None else target_pair
    queries = [4 * target + cell for cell in CELLS if cell not in visible[target]]
    witness_calls = [4 * witness + cell for cell in next_cells(CELLS, set(visible[witness]))]
    native = sorted([*source_candidates(visible), *witness_calls])
    assert not set(native).intersection(queries)
    states = direct_states(history, visible, retain_axes=with_stages)
    scopes = tuple(f"trace/{kind}" for kind in TARGETS)
    selected, _ = best(states, scopes, queries, following=native)
    ordinary, _ = best(states, native, queries, following=native)
    row = {"world": number, "target": target, "witness": witness, "queries": queries, "approvedNative": native,
           "sourceStore": shared.pop(), "initialRecords": [item.__dict__ for item in observations],
           "first": {"trace": selected, "fixed_trace": f"trace/{target}", "declared": "declared/" + selected[-1], "ordinary": ordinary}}
    if with_stages:
        row["first"].update(steps=f"steps/{target}", fixed_trace=f"trace3/{target}")
    return row, states, visible, observations


def run_action(db, tools, counts, row, action, marker, calibration):
    number = row["world"]
    if isinstance(action, int):
        rejected, store = capture_native(tools, counts, number, *divmod(action, 4), 1, marker)
        assert store is None
        return rejected, {}
    kind = int(action[-1])
    if action.startswith("declared/"):
        namespace = declared(db, number, kind)
        return int(namespace == row["sourceStore"]), {"declared_store": namespace}
    with_stages = action.startswith("steps/")
    cell = 3 if with_stages or action.startswith("trace3/") else 0
    arguments = payload(number, kind, cell, 0, ("trace-steps-" if with_stages else "trace-") + marker)
    transport = TRANSPORTS[(number + kind) % 2]
    counts[transport] += 1
    response = tools[transport](arguments)
    rejected, store = checked(response, arguments)
    assert rejected == 0 and store is not None
    attached = int(store == row["sourceStore"])
    if with_stages:
        mapping = calibration[str(int(alternate(number)))]
        axes = sorted(mapping[name] for name in response["executed_steps"])
        assert attached or not axes
        return (attached, axes), response
    return attached, response


def after_first(db, tools, counts, calibration, row, states, visible, observations):
    plan = {}
    for method, action in row["first"].items():
        value, evidence = run_action(db, tools, counts, row, action, f"first-{row['world']}-{method}", calibration)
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
        add_scoped_states(states, nominal, known, (None,) * 8, retain_axes=first.startswith("steps/"))
        output[name] = forecast(branch([(bits, links, mass) for (bits, links), mass in states.items()], first, reading), queries)
    return output


def finish(db, tools, counts, models, calibration, candidate, row, states, visible, observations):
    outcomes, forecasts = {}, {}
    number = row["world"]
    for method, step in row["afterFirst"].items():
        first, reading, action = row["first"][method], step["value"], step["following"]
        value, _ = run_action(db, tools, counts, row, action, f"second-{number}-{method}", calibration)
        outcomes[method] = value
        conditioned = branch(states, first, reading)
        queries = row["queries"]
        forecasts[method] = forecast(branch(conditioned, action, value), queries)
        if method == candidate:
            neural = neural_forecast(models, visible, observations, queries, first, reading, action, value)
            forecasts.update(neural)
            changed = forecast(branch(conditioned, action, 1 - value), queries) != forecasts[method]
            confirmed, _ = run_action(db, tools, counts, row, action, f"correction-{number}-{method}", calibration)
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


def summarize(rows, candidate="trace"):
    groups = defaultdict(list)
    for row in rows:
        errors = {name: mean((p - y) ** 2 for p, y in zip(values, row["labels"], strict=True))
                  for name, values in row["forecasts"].items()}
        transport = TRANSPORTS[(row["world"] + row["target"]) % 2]
        for key in ("all", row["group"], row["parser"], transport, f"target/{row['target']}"):
            groups[key].append(errors)
    scores = {name: {arm: mean(item[arm] for item in cohort) for arm in cohort[0]} for name, cohort in groups.items()}
    controls = STAGE_CONTROLS if candidate == "steps" else CONTROLS
    intervals = {arm: confidence_interval([item[arm] - item[candidate] for item in groups["all"]])
                 for arm in dict.fromkeys((*controls, "fixed_trace"))}
    total_ = scores["all"]
    comparison = (min(controls, key=total_.get),) if candidate == "steps" else controls
    gates = {"sameBudgetGain": all(total_[name] - total_[candidate] >= .01 for name in controls),
             "boundedGroups": all(values[candidate] - values[name] <= .005 for key, values in scores.items()
                                  if key != "all" for name in controls),
             "pairedInterval": all(intervals[name][0] > 0 for name in comparison)}
    neural = all(total_[control] - total_["pairs"] >= .01 for control in (candidate, "events"))
    return scores, intervals, gates, neural


def calibrate_stages(db, tools, numbers):
    mapping = {}
    for number in numbers:
        transport = TRANSPORTS[number % 2]
        declared_key, = db.execute("SELECT executed FROM routing WHERE world = ? AND kind = 2", (number,)).fetchone()
        observed = {}
        for axis in (-1, 0, 1, 2):
            version = f"calibration-{axis + 1}"
            mask = 0 if axis == -1 else 1 << axis
            db.execute("UPDATE entries SET stages = ? WHERE world = ? AND kind = 2 AND store = ?", (mask, number, declared_key))
            db.execute("UPDATE routing SET version = ? WHERE world = ? AND kind = 2", (version, number))
            db.commit()
            request = payload(number, 2, 3, 0, f"trace-steps-calibration-{number}-{axis}")
            response = tools[transport](request)
            result, origin = checked(response, request, version)
            assert result == 0 and origin == declared_key
            if axis == -1:
                assert not response["executed_steps"]
            else:
                step, = response["executed_steps"]
                assert step not in observed
                observed[step] = axis
        mapping[str(int(alternate(number)))] = observed
    return mapping


def evaluate(release, weights, *, with_stages=False):
    torch.set_num_threads(1)
    fixtures = dataset(90000) if with_stages else dataset()
    calibration_numbers = (92000, 92003) if with_stages else ()
    candidate = "steps" if with_stages else "trace"
    counts = Counter()
    models, training = restore_training(weights, FROZEN, ARCHITECTURES)
    history = HistoricalPolicies([partial_world("development", number) for number in range(DEVELOPMENT)])
    with TemporaryDirectory() as directory:
        database = Path(directory) / "executed-routes.sqlite3"
        with closing(sqlite3.connect(database)) as db:
            install(db, {**fixtures, **{number: (1, 1) for number in calibration_numbers}})
            with (http_tool(partial(resolve, database), published=API, endpoint=ROUTE, structured=True) as http,
                  mcp_tool(__file__, arguments=(str(database),), structured=True) as mcp):
                tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
                calibration = calibrate_stages(db, tools, calibration_numbers) if with_stages else {}
                first = [capture(tools, counts, history, number, with_stages=with_stages) for number in fixtures]
                selection_seal = seal([row for row, *_ in first])
                planned = [after_first(db, tools, counts, calibration, *items) for items in first]
                followup_seal = seal([row for row, *_ in planned])
                rows = [finish(db, tools, counts, models, calibration, candidate, *items) for items in planned]
                forecast_seal = seal(rows)
                for row in rows:
                    number = row["world"]
                    row["labels"] = [capture_native(tools, counts, number, *divmod(point, 4), 1, f"held-{number}-{point}")[0]
                                     for point in row["queries"]]
                    links = fixtures[number]
                    row["group"] = f"target-{links[row['target'] - 2]}-witness-{links[row['witness'] - 2]}"
                    row["parser"] = "alternate_parsers" if alternate(number) else "original_parsers"
                version_checks = receipt_controls(db, tools, rows[:16])
    scores, intervals, gates, neural = summarize(rows, candidate)
    assert sum(counts.values()) == sum(len(row["initialRecords"]) + len(row["labels"]) + 2 * len(row["first"]) for row in rows)
    return {"run": 493 if with_stages else 492, "releaseCommit": release, "weightSha256": training["weightSha256"], "worlds": len(rows),
            "stageCalibration": calibration, "calibrationCalls": 4 * len(calibration_numbers),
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
        parser.add_argument("--active-stages", action="store_true")
        args = parser.parse_args()
        print(json.dumps(evaluate(args.release_commit, args.weights, with_stages=args.active_stages), sort_keys=True, separators=(",", ":")))
