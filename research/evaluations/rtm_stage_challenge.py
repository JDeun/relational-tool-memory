"""Compare a one-call benign operator challenge with native policy observations."""

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from functools import cache, partial
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Literal

import torch
from pydantic import BaseModel
from rtm_directional_transport_holdout import Payload, http_tool, mcp_tool, stdio
from rtm_executed_route_provider import alternate, checked, payload
from rtm_executed_route_transfer import calibrate_stages, capture_native, run_action
from rtm_learned_competing_readout import FROZEN, neural_nominal
from rtm_learned_source_acquisition import HistoricalPolicies, observation, seal
from rtm_ordered_stage_transfer import (
    CALIBRATION,
    OPERATORS,
    capture,
    held_worlds,
    historical,
    install_ordered,
    posterior,
    predict,
    resolve,
)
from rtm_partial_source_transfer import ARCHITECTURES, partial_world
from rtm_sparse_policy_transfer import DEVELOPMENT, restore_training
from rtm_stage_operation_transfer import MODELS, report
from rtm_stage_value_transfer import validate_transitions
from rtm_workload_probe_transport import ROUTE, TRANSPORTS


class Challenge(BaseModel):
    axis: Literal[0, 1, 2]
    bit: Literal[0, 1]


class ChallengePayload(Payload):
    challenge: Challenge | None = None


API = {"openapi": "3.1.0", "info": {"title": "Approved parser stage diagnostic", "version": "1"}, "paths": {ROUTE: {
    "post": {"requestBody": {"content": {"application/json": {"schema": ChallengePayload.model_json_schema()}}}}}}}


@cache
def suffix(layout, axis, bit):
    seen = []
    for stage, operator in layout:
        if stage >= axis:
            after = OPERATORS[operator][bit]
            seen.append((bit, after))
            bit = after
    return tuple(seen)


def condition(states, action):
    mode, index, bit = action
    groups = defaultdict(Counter)
    for (table, layout), mass in states.items():
        value = table[index] if mode == "native" else suffix(layout, index, bit)
        groups[value][table] += mass
    return groups


def expected_loss(groups, queries):
    total = sum(sum(states.values()) for states in groups.values())
    return sum(sum(states.values()) / total * mean(p * (1 - p) for p in predict(states, queries)) for states in groups.values())


def select(db, tools, calls, calibration, history, item):
    row, visible, records = item
    stage, receipt = run_action(db, tools, calls, row, row["first"], f"challenge-first-{row['world']}", calibration)
    mapping = calibration[str(int(alternate(row["world"])))]
    trace = tuple(validate_transitions(receipt, mapping))
    filters = (row["target"], *stage, trace)
    states = posterior(visible, historical(history, visible), *filters, with_layout=True)["ordered"]
    assert states
    ordinary = [("native", point, 0) for point in row["approvedNative"]]
    suffixes = [("challenge", axis, 1 - before) for axis, (before, _) in zip(stage[1], trace, strict=True)]
    plans = {action: condition(states, action) for action in (*ordinary, *suffixes)}
    losses = {action: expected_loss(groups, row["queries"]) for action, groups in plans.items()}
    native = min(ordinary, key=lambda action: (round(losses[action], 11), action))
    selected = min(plans, key=lambda action: (round(losses[action], 11), action[0] != "native", action))
    actions = {"native": native, "fixed": suffixes[0] if suffixes else native, "selected": selected}
    after = {"receipt": receipt, "step": stage, "actions": actions}
    return {**row, "afterFirst": after}, visible, records, filters, plans


def take(db, tools, calls, calibration, row, action, label):
    mode, index, bit = action
    marker = f"challenge-{label}-{row['world']}"
    if mode == "native":
        return run_action(db, tools, calls, row, index, marker, calibration)
    number, kind = row["world"], row["target"]
    request = {**payload(number, kind, 3, 0, f"trace-steps-{marker}"), "challenge": {"axis": index, "bit": bit}}
    transport = TRANSPORTS[(number + kind) % 2]
    calls[transport] += 1
    receipt = tools[transport](request)
    rejected, store = checked(receipt, request)
    mapping = calibration[str(int(alternate(number)))]
    values = validate_transitions(receipt, mapping)
    assert rejected == 0 and store == row["sourceStore"]
    assert [mapping[step] for step, _, _ in receipt["executed_transitions"]] == [axis for axis in row["afterFirst"]["step"][1] if axis >= index]
    assert values[0][0] == bit
    return tuple(values), receipt


def predictions(models, row, visible, records, filters, action, value):
    if action[0] == "native":
        kind, cell = divmod(action[1], 4)
        checked = [known.copy() for known in visible]
        checked[kind][cell] = value
        records = (*records, observation("actual-follow-up", kind, cell, 1, value))
    else:
        checked = visible
    estimates = {}
    for name, memory in models.items():
        nominal = neural_nominal(memory, records, checked)
        model_states = posterior(checked, [((None,) * 8, nominal)], *filters, with_layout=True)["ordered"]
        if action[0] == "challenge":
            states = condition(model_states, action).get(value, {})
        else:
            states = Counter()
            for (outcomes, _), mass in model_states.items():
                states[outcomes] += mass
        estimates[name] = predict(states, row["queries"])
    return estimates


def finish(db, tools, calls, calibration, models, item):
    row, visible, records, filters, plans = item
    actions = row["afterFirst"]["actions"]
    results = {}
    for name, action in actions.items():
        if action not in results:
            results[action] = take(db, tools, calls, calibration, row, action, name)
    forecasts = {name: predict(plans[action].get(results[action][0], {}), row["queries"]) for name, action in actions.items()}
    selected = actions["selected"]
    observed = results[selected][0]
    assert observed in plans[selected]
    output = predictions(models, row, visible, records, filters, selected, observed)
    alternatives = {value: sum(weights.values()) for value, weights in plans[selected].items() if value != observed}
    alternate_value = max(alternatives, key=alternatives.get) if alternatives else observed
    wrong = predict(plans[selected].get(alternate_value, {}), row["queries"])
    wrong_models = predictions(models, row, visible, records, filters, selected, alternate_value)
    recovered, _ = take(db, tools, calls, calibration, row, selected, "replay")
    assert recovered == observed and predict(plans[selected][recovered], row["queries"]) == forecasts["selected"]
    assert predictions(models, row, visible, records, filters, selected, recovered) == output
    changed = {"selected": wrong != forecasts["selected"], **{name: wrong_models[name] != output[name] for name in output}}
    return {**row, "afterSecond": {name: results[action] for name, action in actions.items()},
            "forecasts": {**forecasts, **output}, "changedOnCorrection": changed, "distinctSecondCalls": len(results)}


def run(release):
    torch.set_num_threads(1)
    worlds = held_worlds(102000, "rtm/504/operator-challenge")
    calls = Counter()
    history = HistoricalPolicies([partial_world("development", number) for number in range(DEVELOPMENT)])
    with TemporaryDirectory(prefix="rtm-stage-challenge-") as directory:
        root = Path(directory)
        for name in ("training.json", "pairs.safetensors", "events.safetensors"):
            (root / name).symlink_to(MODELS / f"rtm-transfer-474-{name}")
        models, training = restore_training(root, FROZEN, ARCHITECTURES)
        database = root / "policies.sqlite"
        with closing(sqlite3.connect(database)) as db:
            install_ordered(db, worlds)
            with (http_tool(partial(resolve, database, allow_challenge=True), published=API, endpoint=ROUTE, structured=True) as http,
                  mcp_tool(__file__, arguments=(str(database),), structured=True) as mcp):
                tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
                calibration = calibrate_stages(db, tools, CALIBRATION)
                initial = [capture(tools, calls, world) for world in worlds]
                decision = seal([row for row, *_ in initial])
                planned = [select(db, tools, calls, calibration, history, item) for item in initial]
                planned_digest = seal([row for row, *_ in planned])
                rows = [finish(db, tools, calls, calibration, models, item) for item in planned]
                forecast_digest = seal(rows)
                for row in rows:
                    world, target = row["world"], row["target"]
                    row["labels"] = [capture_native(tools, calls, world, *divmod(point, 4), 1, f"held-{world}-{point}")[0]
                                     for point in row["queries"]]
                    row["semantics"], links = worlds[world]
                    row["connection"] = f"target-{links[target - 2]}-witness-{links[row['witness'] - 2]}"
                    row["parser"] = "ipaddress" if alternate(world) else "csv"
                    row["transport"] = TRANSPORTS[(world + target) % 2]
    assert sum(calls.values()) == sum(len(row["initialRecords"]) + len(row["labels"]) + 2 + row["distinctSecondCalls"] for row in rows)
    outside = []
    for row in rows:
        indices = [index for index, point in enumerate(row["queries"]) if point % 4 != 3]
        assert indices
        outside.append({**row, "labels": [row["labels"][i] for i in indices], "forecasts": {
            name: [values[i] for i in indices] for name, values in row["forecasts"].items()}})
    return {"run": 504, "releaseCommit": release, "weightSha256": training["weightSha256"], "stageCalibration": calibration,
            "calibrationCalls": 4 * len(CALIBRATION), "worlds": len(rows), "heldRequests": sum(len(row["labels"]) for row in rows),
            "physicalTransportCalls": calls, "decisionCommitment": decision, "planCommitment": planned_digest,
            "forecastCommitment": forecast_digest, "challengesSelected": sum(row["afterFirst"]["actions"]["selected"][0] == "challenge" for row in rows),
            "summary": report(rows, candidate="selected", controls=("native", "fixed")), "otherProfiles": {
                "heldRequests": sum(len(row["labels"]) for row in outside), **report(outside, candidate="selected", controls=("native", "fixed"))},
            "rows": rows}


def audit(artifact):
    assert artifact["run"] == 504
    rows = artifact["rows"]
    after_holdout = {"labels", "connection", "transport", "parser", "semantics"}
    after_plan = {"afterSecond", "forecasts", "changedOnCorrection", "distinctSecondCalls"}
    for name, excluded in (("decisionCommitment", after_plan | {"afterFirst"}),
                           ("planCommitment", after_plan), ("forecastCommitment", set())):
        assert seal([{key: val for key, val in row.items() if key not in after_holdout | excluded} for row in rows]) == artifact[name]
    counts = Counter()
    for row in rows:
        world, target = row["world"], row["target"]
        after = row["afterFirst"]
        mapping = artifact["stageCalibration"][str(int(alternate(world)))]
        initial = payload(world, target, 3, 0, f"trace-steps-challenge-first-{world}")
        rejected, store = checked(after["receipt"], initial)
        trace = validate_transitions(after["receipt"], mapping)
        axes = sorted(mapping[step] for step in after["receipt"]["executed_steps"])
        assert rejected == 0 and after["step"] == [int(store == row["sourceStore"]), axes]
        challenges = {axis: 1 - before for axis, (before, _) in zip(axes, trace, strict=True)}
        assert not set(row["queries"]).intersection(row["approvedNative"])
        assert after["actions"]["native"][0] == "native"
        assert after["actions"]["fixed"] == (["challenge", axes[0], challenges[axes[0]]] if axes else after["actions"]["native"])
        receipts = {}
        kinds = [record["descriptor"][:4].index(1) for record in row["initialRecords"]]
        kinds.extend([target, *(point // 4 for point in row["queries"])])
        for name in ("native", "fixed", "selected"):
            action = tuple(after["actions"][name])
            mode, index, bit = action
            observed, receipt = row["afterSecond"][name]
            if mode == "native":
                assert index in row["approvedNative"] and observed in (0, 1) and not receipt
            else:
                assert mode == "challenge" and challenges[index] == bit
                first_name = receipts.get(action, name)
                request = {**payload(world, target, 3, 0, f"trace-steps-challenge-{first_name}-{world}"),
                           "challenge": {"axis": index, "bit": bit}}
                result, origin = checked(receipt, request)
                transitions = validate_transitions(receipt, mapping)
                assert result == 0 and origin == row["sourceStore"] and transitions[0][0] == bit
                assert observed == [list(transition) for transition in transitions]
                assert [mapping[step] for step, _, _ in receipt["executed_transitions"]] == [axis for axis in axes if axis >= index]
            kind = index // 4 if mode == "native" else target
            if action not in receipts:
                kinds.append(kind)
            if name == "selected":
                kinds.append(kind)
            receipts.setdefault(action, name)
        assert len(receipts) == row["distinctSecondCalls"]
        counts.update(TRANSPORTS[(world + kind) % 2] for kind in kinds)
    assert counts == artifact["physicalTransportCalls"] and sum(len(row["labels"]) for row in rows) == artifact["heldRequests"]
    return {"verifiedWorlds": len(rows), "verifiedHeldRequests": artifact["heldRequests"], "physicalTransportCalls": counts}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(resolve, Path(sys.argv[2]), allow_challenge=True), name="Approved stage diagnostic", structured=True,
              payload_model=ChallengePayload)
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--release-commit")
        parser.add_argument("--audit", type=Path)
        args = parser.parse_args()
        if bool(args.audit) == bool(args.release_commit):
            parser.error("Choose a release commit to run the trial or a result file to audit.")
        result = audit(json.loads(args.audit.read_text())) if args.audit else run(args.release_commit)
        print(json.dumps(result, separators=(",", ":"), sort_keys=True))
