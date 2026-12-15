"""Compare typed forecasts after an explicit run of both native validators."""

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Literal

import torch
from rtm_aligned_failure_training import MAPS, POLICIES, generate, restore
from rtm_aligned_failure_transfer import checked, select_probe, target_weights
from rtm_coordinate_diagnostics import (
    CLASS,
    COORDINATES,
    STAGES,
    checked_diagnostic,
    expected_brier,
    install,
    observed_record,
    read,
    scope,
)
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_typed_failure_training import (
    CELLS,
    JOINT,
    OUTCOMES,
    TARGETS,
    TypedObservation,
    feature,
    policy_outcome,
    seed_points,
)
from rtm_typed_failure_transfer import (
    PROFILES,
    ROUTE,
    SCHEMA,
    TRANSPORTS,
    VERSION,
    Sample,
    confidence_interval,
    execute_id,
    held_worlds,
    native_validators,
    payload,
    prepare,
    seal,
)
from torch.nn.functional import one_hot

from rtm_service.versioned_execution import recover_stage_transitions, request_identity

RUN = 518
START = 118000
SPLIT = "rtm/518/full-validation"
CHECKS = {1: "syntax-check", 2: "limit-check"}
SYNTAX, LIMIT, ORDER = torch.tensor(POLICIES).T


class DiagnosticSample(Sample):
    diagnostic: Literal["context", "full"] | None = None


API = {"openapi": "3.1.0", "info": {"title": "Independent native validation", "version": "1"}, "paths": {ROUTE: {
    "post": {"requestBody": {"content": {"application/json": {"schema": DiagnosticSample.model_json_schema()}}}}}}}


def reserved_cell(world, target):
    seen = seed_points(world, target)
    eligible = [cell for cell in CELLS if (target, cell, JOINT) not in seen]
    return eligible[world % len(eligible)]


def resolve(database, **arguments):
    world, tool, faults = arguments["world"], arguments["tool"], arguments["faults"]
    mode = arguments.get("diagnostic")
    cell = PROFILES.index(arguments["profile"])
    if mode:
        target = TARGETS[world // 4 % 2]
        allowed = faults == 0 if mode == "context" else faults == JOINT and cell == reserved_cell(world, target)
        if tool != target or not allowed:
            raise ValueError("The diagnostic request is outside the approved target and input.")
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        syntax, limit, first, mapping = db.execute(
            "SELECT syntax, maximum, first, coordinate_map FROM policies WHERE world=? AND tool=?", (world, tool)
        ).fetchone()
        normalized = json.loads(mapping)[cell]
        validators = native_validators(db, world, PROFILES[normalized], faults, (syntax, limit, first))
        failures = {}
        for stage in (first, 3 - first):
            failures[stage] = int(not validators[stage]())
            if failures[stage] and mode != "full":
                break
    outcome = 0 if mode == "full" else next((stage for stage, failed in failures.items() if failed), 0)
    identity = request_identity(arguments, {})
    receipt = {"scope": scope(arguments), "request_sha256": identity, "attempt": execute_id(identity),
               "policy_version": VERSION, "status": "completed", "outcome": int(outcome != 0)}
    if outcome:
        receipt["failure_code"] = OUTCOMES[outcome]
    packet = {"receipt": receipt}
    if mode == "context":
        first, second = normalized & 1, normalized >> 1
        packet.update(executed_steps=list(STAGES), executed_transitions=[[STAGES[0], 0, first], [STAGES[1], first, second]])
    if mode == "full":
        steps = [CHECKS[stage] for stage in failures]
        first, second = failures.values()
        packet.update(executed_steps=steps, executed_transitions=[[steps[0], 0, first], [steps[1], first, second]])
    return {"evidence": packet, "checks": len(failures)}


def verify(response, arguments, point):
    packet = response["evidence"]
    mode = arguments.get("diagnostic")
    if mode == "context":
        assert response["checks"] == 2
        return checked_diagnostic(packet, arguments, point[1])
    if mode == "full":
        assert response["checks"] == 2
        request = request_identity(arguments, {})
        query = {"payload": arguments, "context": {}, "schema_sha256": SCHEMA}
        reading = recover_stage_transitions(execute_id(request), VERSION, point[1], lookup=lambda _: packet,
                                           query=query, evidence_scope=scope(arguments))
        assert set(reading["executed_steps"]) == set(CHECKS.values())
        bad = {stage: state for stage, _, state in reading["executed_transitions"]}
        first = int(reading["executed_steps"][0] == CHECKS[2])
        return 4 * first + bad[CHECKS[1]] + 2 * bad[CHECKS[2]]
    result = checked(packet, arguments)
    assert response["checks"] in ((2,) if result == 0 else (1, 2))
    return result


def request(world, point, marker, mode):
    arguments = payload(world, point, marker)
    if mode != "native":
        arguments["diagnostic"] = mode
    return arguments


def take(tools, counts, world, point, marker, *, mode="native"):
    protocol = TRANSPORTS[(world + point[0]) % 2]
    arguments = request(world, point, marker, mode)
    response = tools[protocol](arguments)
    counts[protocol] += 1
    return verify(response, arguments, point), response


def choices(row, mass):
    reserved = row["reserved"]
    candidates = [("native", cell, faults) for tool, cell, faults in row["approved"]
                  if (tool, cell, faults) != tuple(row["first"])]
    candidates.append(("native", reserved, JOINT))
    candidates.extend(("context", cell, 0) for cell in CELLS)
    extra = ("full", reserved, JOINT)
    queries = CLASS[[4 * cell + faults for _, cell, faults in row["queries"]]]
    losses = {action: round(expected_brier((likelihood(action) * mass).sum(dim=1), queries), 12)
              for action in (*candidates, extra)}
    baseline = min(candidates, key=losses.__getitem__)
    candidate = min((*candidates, extra), key=losses.__getitem__)
    return {"baseline": list(baseline), "candidate": list(candidate), "full": list(extra),
            "expected": {"baseline": losses[baseline], "candidate": losses[candidate], "full": losses[extra]}}


def likelihood(action):
    mode, cell, faults = action
    if mode == "native":
        return CLASS[4 * cell + faults].T[:, None, :]
    if mode == "context":
        return one_hot(COORDINATES[:, cell], 4).T[:, :, None]
    signature = 4 * (ORDER - 1) + ((SYNTAX >> cell) & 1) + 2 * ((LIMIT >> cell) & 1)
    return one_hot(signature, 8).T[:, None, :]


def audit_partition():
    """Check that the full diagnostic refines the ordinary terminal outcome."""
    for cell in CELLS:
        instrument = likelihood(("full", cell, JOINT))
        ordinary = likelihood(("native", cell, JOINT))
        terminal = torch.zeros_like(ordinary)
        assert (instrument.sum(dim=0) == 1).all()
        for signature, branch in enumerate(instrument):
            first = 1 + (signature >> 2)
            result = next((stage for stage in (first, 3 - first) if signature & stage), 0)
            terminal[result] += branch
        assert torch.equal(terminal, ordinary)
    return len(POLICIES) * len(CELLS)


def observed_records(row, action, result, group):
    mode, cell, faults = action
    target = row["target"]
    if mode == "full":
        return tuple(TypedObservation(f"{group}/{stage}", group, feature(target, cell, stage), stage if result & stage else 0,
                                      "intervention") for stage in CHECKS)
    if mode == "native":
        return (observed_record(group, (target, cell, faults), result),)
    return ()


def estimate(row, model, mass):
    if mass.sum() == 0:
        return None
    query = torch.tensor([[feature(row["target"], 0, JOINT)]], dtype=torch.float32)
    weights = model.chart_scores(model._aligned, query)[0].double().softmax(dim=0)
    return read(mass * weights[:, None], row)


def evaluate(row, records, model, observed, repeat):
    original, _ = target_weights(records, row["target"])
    forecasts = {}
    for name in ("baseline", "candidate", "full"):
        action = tuple(row["plan"][name])
        value, response = observed[action]
        mass = original * likelihood(action)[value]
        assert mass.sum() > 0
        forecasts[name] = read(mass, row)
        if name == "candidate":
            model.restore((*records, *observed_records(row, action, value, response["evidence"]["receipt"]["attempt"])), 1)
            forecasts["learnedCandidate"] = estimate(row, model, mass)

    full = tuple(row["plan"]["full"])
    value, response = observed[full]
    repeat_value, repeat_response = repeat
    assert value == repeat_value
    receipt = response["evidence"]["receipt"]["attempt"]
    assert receipt != repeat_response["evidence"]["receipt"]["attempt"]
    normal = ("native", row["reserved"], JOINT)
    priority = 1 + (value >> 2)
    ordinary = next((stage for stage in (priority, 3 - priority) if value & stage), 0)
    assert observed[normal][0] == ordinary

    evidence = observed_records(row, full, value, receipt)
    model.restore((*records, *evidence), 1)
    initial = model._aligned
    mass = original * likelihood(full)[value]
    aligned_forecast = estimate(row, model, mass)
    stage = 1 + row["world"] % 2
    item = evidence[stage - 1]
    corrected_value = value ^ stage
    model.correct(replace(item, outcome=stage if corrected_value & stage else 0))
    altered = estimate(row, model, original * likelihood(full)[corrected_value])
    slots_changed = not torch.equal(initial.relations, model._aligned.relations)
    recovered = observed_records(row, full, repeat_value, receipt)
    model.correct(recovered[stage - 1])
    assert all(torch.equal(before, after) for before, after in zip(initial, model._aligned, strict=True))
    assert estimate(row, model, original * likelihood(full)[repeat_value]) == aligned_forecast
    forecasts["fullTerminalOnly"] = read(original * likelihood(normal)[ordinary], row)
    return forecasts, {"changed": altered != aligned_forecast, "slotsChanged": slots_changed, "abstained": altered is None,
                       "furtherFailureFound": value & 3 == 3}


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        scores = {arm: mean(sum((p - int(outcome == cls)) ** 2 for cls, p in enumerate(vector)) / 2
                            for outcome, vector in zip(row["labels"], estimates, strict=True))
                  for arm, estimates in row["forecasts"].items()}
        for group in ("all", row["family"], row["validator"], row["transport"], f"target-{row['target']}"):
            groups[group].append(scores)
    totals = {name: {arm: mean(item[arm] for item in members) for arm in members[0]} for name, members in groups.items()}

    def gate(candidate, baseline):
        diffs = [item[baseline] - item[candidate] for item in groups["all"]]
        gain, interval = mean(diffs), confidence_interval(diffs)
        worst = max(item[candidate] - item[baseline] for group, item in totals.items() if group != "all")
        return {"gain": gain, "interval": interval, "worstGroupRegression": worst,
                "accepted": gain >= .01 and interval[0] > 0 and worst <= .005}

    return {"scores": totals, "planning": gate("candidate", "baseline"),
            "learnedReadout": gate("learnedCandidate", "candidate"),
            "sameProfileComparison": gate("full", "fullTerminalOnly"),
            "fullDiagnosticsSelected": sum(row["plan"]["candidate"][0] == "full" for row in rows),
            "meanExpectedPlanningGain": mean(row["plan"]["expected"]["baseline"] - row["plan"]["expected"]["candidate"] for row in rows),
            "validationChecksByArm": {arm: sum(row["checks"][arm] for row in rows) for arm in ("baseline", "candidate")},
            "corrections": {key: sum(row["correction"][key] for row in rows) for key in rows[0]["correction"]}}


def run(release, training, model):
    counts, rows = Counter(), []
    worlds = held_worlds(start=START, seed=SPLIT)
    with TemporaryDirectory(prefix="rtm-full-validation-") as directory:
        database = Path(directory) / "policies.sqlite"
        with closing(sqlite3.connect(database)) as db:
            install(db, worlds, split=SPLIT)
        with (http_tool(partial(resolve, database), published=API, endpoint=ROUTE, structured=True) as http,
              mcp_tool(__file__, arguments=(str(database),), structured=True) as mcp):
            tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
            prepared = []
            for world in worlds:
                row, _, records = prepare(tools, counts, world, take_records=take)
                target = row["target"]
                row["reserved"] = reserved_cell(world, target)
                row["queries"] = [point for point in row["queries"] if point[1] != row["reserved"]]
                row["first"] = select_probe(row, records)
                value, row["firstReceipt"] = take(tools, counts, world, row["first"], "isolate")
                records.append(observed_record("isolate", row["first"], value))
                mass, _ = target_weights(records, target)
                row["plan"] = choices(row, mass)
                prepared.append((row, records))
                rows.append(row)
            plan_seal = seal(rows)
            for row, records in prepared:
                world, target = row["world"], row["target"]
                actions = dict.fromkeys(tuple(row["plan"][name]) for name in ("baseline", "candidate", "full"))
                actions[("native", row["reserved"], JOINT)] = None
                observed = {}
                for index, (mode, cell, faults) in enumerate(actions):
                    action = mode, cell, faults
                    observed[action] = take(tools, counts, world, (target, cell, faults), f"probe-{index}", mode=mode)
                repeat = take(tools, counts, world, (target, row["reserved"], JOINT), "recheck-full", mode="full")
                row["evidence"] = [[action, response] for action, (_, response) in observed.items()]
                row["recheck"] = repeat[1]
                row["forecasts"], row["correction"] = evaluate(row, records, model, observed, repeat)
                row["checks"] = {arm: observed[tuple(row["plan"][arm])][1]["checks"] for arm in ("baseline", "candidate")}
            forecast_seal = seal(rows)
            for row in rows:
                world, target = row["world"], row["target"]
                actual = [take(tools, counts, world, point, f"held-{i}") for i, point in enumerate(row["queries"])]
                row["labels"], row["heldRecords"] = map(list, zip(*actual, strict=True))
                row["family"] = worlds[world]
                row["validator"] = "json-jsonschema" if world // 2 % 2 else "csv-sqlite"
                row["transport"] = TRANSPORTS[(world + target) % 2]
    return {"run": RUN, "releaseCommit": release, "training": training, "worlds": len(rows),
            "heldRequests": sum(len(row["labels"]) for row in rows), "physicalCalls": counts, "planSeal": plan_seal,
            "forecastSeal": forecast_seal, "summary": summary(rows), "rows": rows}


def audit(artifact, model):
    rows = artifact["rows"]
    scored = {"labels", "heldRecords", "family", "validator", "transport"}
    experiments = {"evidence", "recheck", "forecasts", "correction", "checks"}
    assert seal([{key: value for key, value in row.items() if key not in scored} for row in rows]) == artifact["forecastSeal"]
    assert seal([{key: value for key, value in row.items() if key not in scored | experiments} for row in rows]) == artifact["planSeal"]
    worlds = held_worlds(start=START, seed=SPLIT)
    assert artifact["run"] == RUN and list(worlds) == [row["world"] for row in rows]
    counts = Counter()

    def replay(world, point, marker, response, mode="native"):
        counts[TRANSPORTS[(world + point[0]) % 2]] += 1
        return verify(response, request(world, point, marker, mode), point)

    for row in rows:
        world, target = row["world"], row["target"]
        policies, chart = generate(world, novel=worlds[world] == "novelConditions", split=SPLIT)
        assert row["family"] == worlds[world] and row["reserved"] == reserved_cell(world, target)
        records = [TypedObservation(item["marker"], item["marker"], feature(*item["point"]),
                                    replay(world, item["point"], item["marker"], item["response"]))
                   for item in row["initialRecords"]]
        first = row["first"]
        assert tuple(first) == tuple(select_probe(row, records))
        records.append(observed_record("isolate", first, replay(world, first, "isolate", row["firstReceipt"])))
        mass, _ = target_weights(records, target)
        assert choices(row, mass) == row["plan"]
        observed = {}
        for index, (action, response) in enumerate(row["evidence"]):
            mode, cell, faults = action
            point = (target, cell, faults)
            assert list(point) not in row["queries"]
            actual = replay(world, point, f"probe-{index}", response, mode)
            syntax, limit, order = policies[target]
            expected = {"native": policy_outcome(policies[target], cell, faults),
                        "context": MAPS[chart][cell],
                        "full": 4 * (order - 1) + ((syntax >> cell) & 1) + 2 * ((limit >> cell) & 1)}
            assert actual == expected[mode]
            observed[tuple(action)] = actual, response
        point = (target, row["reserved"], JOINT)
        repeat = replay(world, point, "recheck-full", row["recheck"], "full"), row["recheck"]
        forecasts, correction = evaluate(row, records, model, observed, repeat)
        assert forecasts == row["forecasts"] and correction == row["correction"]
        assert row["checks"] == {arm: observed[tuple(row["plan"][arm])][1]["checks"] for arm in ("baseline", "candidate")}
        for i, (point, label, packet) in enumerate(zip(row["queries"], row["labels"], row["heldRecords"], strict=True)):
            tool, cell, faults = point
            assert replay(world, point, f"held-{i}", packet) == label == policy_outcome(policies[tool], cell, faults)
    assert counts == artifact["physicalCalls"] and summary(rows) == artifact["summary"]
    assert artifact["heldRequests"] == sum(len(row["labels"]) for row in rows)
    return {"worlds": len(rows), "heldRequests": artifact["heldRequests"], "physicalCalls": counts,
            "verifiedStagePartitions": audit_partition()}


def compare(mac, gb10):
    for field in ("releaseCommit", "training", "planSeal", "physicalCalls"):
        assert mac[field] == gb10[field]
    difference = 0
    direct = []
    for left, right in zip(mac["rows"], gb10["rows"], strict=True):
        probabilities = [row["forecasts"]["learnedCandidate"] for row in (left, right)]
        for first, second in zip(*probabilities, strict=True):
            difference = max(difference, *(abs(a - b) for a, b in zip(first, second, strict=True)))
        evidence = [{**row, "forecasts": {key: value for key, value in row["forecasts"].items() if key != "learnedCandidate"}}
                    for row in (left, right)]
        assert evidence[0] == evidence[1]
        withheld = {"labels", "heldRecords", "family", "validator", "transport"}
        direct.append({key: value for key, value in evidence[0].items() if key not in withheld})
    assert difference <= 2e-6
    return {"directForecastSeal": seal(direct), "worlds": len(direct), "maxLearnedProbabilityDifference": difference,
            "fullForecastSealsMatch": mac["forecastSeal"] == gb10["forecastSeal"], "verifiedStagePartitions": audit_partition()}


def decompose(artifact):
    """Factor the diagnostic retrospectively without exposing held labels to prediction."""
    errors = defaultdict(list)
    for row in artifact["rows"]:
        world = row["world"]
        records = []
        for item in row["initialRecords"]:
            point = item["point"]
            arguments = request(world, point, item["marker"], "native")
            value = verify(item["response"], arguments, point)
            records.append(TypedObservation(item["marker"], item["marker"], feature(*point), value))
        first = row["first"]
        value = verify(row["firstReceipt"], request(world, first, "isolate", "native"), first)
        records.append(observed_record("isolate", first, value))
        mass, _ = target_weights(records, row["target"])
        mode, cell, faults = row["plan"]["full"]
        point = row["target"], cell, faults
        signature = verify(row["recheck"], request(world, point, "recheck-full", mode), point)
        priority = 1 + (signature >> 2)
        terminal = next((stage for stage in (priority, 3 - priority) if signature & stage), 0)
        observed = mass * likelihood(("native", cell, faults))[terminal]
        masks = likelihood((mode, cell, faults))
        outcomes = masks[[signature & 3, (signature & 3) + 4]].sum(dim=0)
        start = (signature // 4) * 4
        order = masks[start:start + 4].sum(dim=0)
        forecasts = {"terminal": read(observed, row), "terminalAndOtherStageResults": read(observed * outcomes, row),
                     "terminalAndOrder": read(observed * order, row), "full": read(mass * masks[signature], row)}
        assert forecasts["terminal"] == row["forecasts"]["fullTerminalOnly"] and forecasts["full"] == row["forecasts"]["full"]
        for name, predictions in forecasts.items():
            errors[name].append(mean(sum((p - int(label == cls)) ** 2 for cls, p in enumerate(vector)) / 2
                                     for label, vector in zip(row["labels"], predictions, strict=True)))
    return {"worlds": len(artifact["rows"]), "sameProfileBrier": {name: mean(scores) for name, scores in errors.items()}}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(resolve, Path(sys.argv[2])), name="Independent native validation",
              structured=True, payload_model=DiagnosticSample)
    else:
        parser = argparse.ArgumentParser()
        operation = parser.add_mutually_exclusive_group(required=True)
        operation.add_argument("--release-commit")
        operation.add_argument("--audit", type=Path)
        operation.add_argument("--compare", type=Path, nargs=2, metavar=("MAC", "GB10"))
        operation.add_argument("--decompose", type=Path)
        parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parents[1] / "models")
        args = parser.parse_args()
        torch.set_num_threads(1)
        if args.compare:
            result = compare(*(json.loads(path.read_text()) for path in args.compare))
        elif args.decompose:
            result = decompose(json.loads(args.decompose.read_text()))
        else:
            memories, training = restore(args.weights)
            model = memories["typed"]
            result = audit(json.loads(args.audit.read_text()), model) if args.audit else run(args.release_commit, training, model)
        print(json.dumps(result, separators=(",", ":"), sort_keys=True))
