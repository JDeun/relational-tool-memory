"""Compare actual context instrumentation and an ordinary follow-up at equal calls."""

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from functools import partial
from math import isclose
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Literal

import torch
from rtm_aligned_failure_training import (
    BEHAVIOR,
    INVERSE_MASKS,
    MAPS,
    forecast,
    generate,
    restore,
)
from rtm_aligned_failure_transfer import checked, select_probe, target_weights
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_typed_failure_training import (
    CELLS,
    JOINT,
    OUTCOMES,
    TARGETS,
    TypedObservation,
    feature,
    policy_outcome,
)
from rtm_typed_failure_transfer import (
    PROFILES,
    ROUTE,
    SCHEMA,
    TRANSPORTS,
    VERSION,
    Sample,
    check_native,
    confidence_interval,
    execute_id,
    held_worlds,
    payload,
    prepare,
    seal,
)
from torch.nn.functional import one_hot

from rtm_service.versioned_execution import (
    recover_stage_transitions,
    request_identity,
    stage_measurement_value,
)

RUN = 512
START = 114000
SPLIT = "rtm/512/native-coordinate"
STAGES = ("normalize-first-input", "normalize-second-input")
COORDINATES = torch.tensor(MAPS)
CLASS = one_hot(BEHAVIOR, len(OUTCOMES)).double()


class DiagnosticSample(Sample):
    diagnostic: Literal["context"] | None = None


API = {"openapi": "3.1.0", "info": {"title": "Executed input normalization", "version": "1"}, "paths": {ROUTE: {
    "post": {"requestBody": {"content": {"application/json": {"schema": DiagnosticSample.model_json_schema()}}}}}}}


def install(db, worlds, *, split=SPLIT):
    db.execute("""CREATE TABLE policies (world INTEGER, tool INTEGER, syntax INTEGER, maximum INTEGER,
                first INTEGER, coordinate_map TEXT NOT NULL, PRIMARY KEY (world, tool))""")
    for world, family in worlds.items():
        policies, chart = generate(world, novel=family == "novelConditions", split=split)
        for tool, (syntax, limit, order) in enumerate(policies):
            mapping = MAPS[0]
            if tool in TARGETS:
                mapping = MAPS[chart]
                syntax, limit = INVERSE_MASKS[chart, [syntax, limit]].tolist()
            db.execute("INSERT INTO policies VALUES (?, ?, ?, ?, ?, ?)", (world, tool, syntax, limit, order, json.dumps(mapping)))
    db.commit()


def scope(arguments):
    return f"typed-{arguments['world']}-{arguments['tool']}"


def resolve(database, **arguments):
    world, tool, faults = arguments["world"], arguments["tool"], arguments["faults"]
    diagnostic = arguments.get("diagnostic") == "context"
    if diagnostic and (tool != TARGETS[world // 4 % 2] or faults != 0):
        raise ValueError("Context diagnostics require the approved benign target request.")
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        syntax, limit, order, mapping = db.execute("SELECT syntax, maximum, first, coordinate_map FROM policies WHERE world=? AND tool=?",
                                                   (world, tool)).fetchone()
        normalized = json.loads(mapping)[PROFILES.index(arguments["profile"])]
        outcome = check_native(db, world, PROFILES[normalized], faults, (syntax, limit, order))
    identity = request_identity(arguments, {})
    receipt = {"scope": scope(arguments), "request_sha256": identity, "attempt": execute_id(identity),
               "policy_version": VERSION, "status": "completed", "outcome": int(outcome != 0)}
    if outcome:
        receipt["failure_code"] = OUTCOMES[outcome]
    packet = {"receipt": receipt}
    if diagnostic:
        assert outcome == 0
        first, second = normalized & 1, normalized >> 1
        packet.update(executed_steps=list(STAGES), executed_transitions=[[STAGES[0], 0, first], [STAGES[1], first, second]])
    return packet


def checked_diagnostic(packet, arguments, cell):
    request = request_identity(arguments, {})
    envelope = {"payload": arguments, "context": {}, "schema_sha256": SCHEMA}
    reading = recover_stage_transitions(execute_id(request), VERSION, cell, lookup=lambda _: packet,
                                       query=envelope, evidence_scope=scope(arguments))
    assert reading["executed_steps"] == list(STAGES)
    bits = [stage_measurement_value(reading, cell, VERSION, scope=scope(arguments), request_sha256=request,
                                    settings={"stage": stage, "projection": "after"}) for stage in STAGES]
    return bits[0] + 2 * bits[1]


def take(tools, counts, world, point, marker, *, diagnostic=False):
    arguments = payload(world, point, marker)
    if diagnostic:
        arguments["diagnostic"] = "context"
    protocol = TRANSPORTS[(world + point[0]) % 2]
    counts[protocol] += 1
    packet = tools[protocol](arguments)
    observed = checked_diagnostic(packet, arguments, point[1]) if diagnostic else checked(packet, arguments)
    return observed, packet


def expected_brier(branches, queries):
    mass = branches.sum(-1)
    totals = torch.einsum("kp,qpc->kqc", branches, queries)
    forecast = totals / mass.clamp_min(1e-15)[:, None, None]
    return float(((1 - forecast.square().sum(dim=-1)).mean(dim=-1) * mass).sum() / (2 * mass.sum()))


def second_plan(row, records):
    target = row["target"]
    mass, _ = target_weights(records, target)
    queries = CLASS[[4 * cell + faults for _, cell, faults in row["queries"]]]
    natives = {}
    for _, cell, faults in row["approved"]:
        point = (target, cell, faults)
        if tuple(row["intervention"]) != point:
            masks = CLASS[4 * cell + faults].T
            natives[point] = expected_brier(masks * mass.sum(0), queries)
    diagnostics = {(target, cell, 0): expected_brier(one_hot(COORDINATES[:, cell], len(CELLS)).T.double() @ mass, queries)
                   for cell in CELLS}
    native = min(natives, key=lambda point: (round(natives[point], 12), point))
    diagnostic = min(diagnostics, key=lambda point: (round(diagnostics[point], 12), point))
    mode = "diagnostic" if round(diagnostics[diagnostic], 12) < round(natives[native], 12) else "native"
    return {"native": native, "diagnostic": diagnostic, "adaptive": mode}


def observed_record(marker, point, value):
    return TypedObservation(marker, marker, feature(*point), value, "intervention")


def read(distribution, row):
    return forecast(distribution.sum(dim=0), torch.tensor([feature(*point) for point in row["queries"]])).tolist()


def followup(tools, counts, model, row, records):
    world, target = row["world"], row["target"]
    plan = row["secondPlan"]
    ordinary, ordinary_receipt = take(tools, counts, world, plan["native"], "extra-native")
    observed, proof = take(tools, counts, world, plan["diagnostic"], "coordinate", diagnostic=True)
    diagnosed, replay = take(tools, counts, world, plan["diagnostic"], "recheck-coordinate", diagnostic=True)
    assert diagnosed == observed
    native_records = (*records, observed_record("extra-native", plan["native"], ordinary))
    original, _ = target_weights(records, target)
    native, _ = target_weights(native_records, target)
    cell = plan["diagnostic"][1]
    matching = COORDINATES[:, cell] == observed
    diagnostic = original * matching[:, None]
    assert matching.sum() == 2
    diagnostic_forecast = read(diagnostic, row)
    wrong = original * (COORDINATES[:, cell] == (observed ^ 1))[:, None]
    changed = read(wrong, row) != diagnostic_forecast
    restored = original * (COORDINATES[:, cell] == diagnosed)[:, None]
    assert torch.equal(diagnostic, restored) and read(restored, row) == diagnostic_forecast
    adaptive = plan["adaptive"]
    direct = diagnostic if adaptive == "diagnostic" else native
    model.restore(records if adaptive == "diagnostic" else native_records, 1)
    query = torch.tensor([[feature(target, 0, JOINT)]], dtype=torch.float32)
    scores = model.chart_scores(model._aligned, query)[0].double().softmax(dim=0)
    return {**row, "nativeReceipt": ordinary_receipt, "diagnosticReceipt": proof, "diagnosticReplay": replay,
            "changedOnCoordinateCorrection": changed, "remainingMappings": int(matching.sum()),
            "forecasts": {"base": read(original, row), "native": read(native, row), "diagnostic": diagnostic_forecast,
                          "adaptive": read(direct, row), "learnedAdaptive": read(direct * scores[:, None], row)}}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        scores = {name: mean(sum((value - int(label == cls))**2 for cls, value in enumerate(p)) / 2
                             for label, p in zip(row["labels"], values, strict=True))
                  for name, values in row["forecasts"].items()}
        for group in ("all", row["family"], row["validator"], row["transport"], f"target-{row['target']}"):
            groups[group].append(scores)
    totals = {group: {name: mean(row[name] for row in members) for name in members[0]} for group, members in groups.items()}
    gains = {arm: totals["all"]["native"] - totals["all"][arm] for arm in ("diagnostic", "adaptive", "learnedAdaptive")}
    intervals = {arm: confidence_interval([row["native"] - row[arm] for row in groups["all"]]) for arm in gains}
    worst = max(scores["adaptive"] - scores["native"] for group, scores in totals.items() if group != "all")
    return {"scores": totals, "gainsOverNative": gains, "intervals": intervals, "worstGroupRegression": worst,
            "accepted": gains["adaptive"] >= .01 and intervals["adaptive"][0] > 0 and worst <= .005,
            "adaptiveChoices": dict(Counter(row["secondPlan"]["adaptive"] for row in rows)),
            "changedOnCoordinateCorrection": sum(row["changedOnCoordinateCorrection"] for row in rows)}


def run(release, weights, worlds):
    torch.set_num_threads(1)
    memories, training = restore(weights)
    counts = Counter()
    with TemporaryDirectory(prefix="rtm-coordinates-") as directory:
        store = Path(directory) / "policies.sqlite"
        with closing(sqlite3.connect(store)) as db:
            install(db, worlds)
        with (http_tool(partial(resolve, store), published=API, endpoint=ROUTE, structured=True) as http,
              mcp_tool(__file__, arguments=(str(store),), structured=True) as mcp):
            tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
            initial = [prepare(tools, counts, world, take_records=take) for world in worlds]
            initial_commitment = seal([row for row, *_ in initial])
            plans = [({**row, "intervention": select_probe(row, records)}, records) for row, _, records in initial]
            first_commitment = seal([row for row, _ in plans])
            prepared = []
            for row, records in plans:
                point = row["intervention"]
                seen, receipt = take(tools, counts, row["world"], point, "isolate")
                active = (*records, observed_record("isolate", point, seen))
                prepared.append(({**row, "firstReceipt": receipt, "secondPlan": second_plan(row, active)}, active))
            extra_commitment = seal([row for row, _ in prepared])
            rows = [followup(tools, counts, memories["typed"], row, records) for row, records in prepared]
            forecast_commitment = seal(rows)
            for row in rows:
                world, target = row["world"], row["target"]
                actual = [take(tools, counts, world, point, f"held-{i}") for i, point in enumerate(row["queries"])]
                row["labels"], row["heldRecords"] = map(list, zip(*actual, strict=True))
                row["family"] = worlds[world]
                row["validator"] = "json-jsonschema" if world // 2 % 2 else "csv-sqlite"
                row["transport"] = TRANSPORTS[(world + target) % 2]
    return {"run": RUN, "releaseCommit": release, "training": training, "worlds": len(rows),
            "heldRequests": sum(len(row["labels"]) for row in rows), "physicalCalls": dict(counts),
            "initialCommitment": initial_commitment, "firstPlanCommitment": first_commitment,
            "secondPlanCommitment": extra_commitment, "forecastCommitment": forecast_commitment,
            "summary": summarize(rows), "rows": rows}


def audit(artifact):
    torch.set_num_threads(1)
    assert artifact["run"] == RUN
    rows = artifact["rows"]
    scored = {"labels", "heldRecords", "family", "validator", "transport"}
    forecasts = {"nativeReceipt", "diagnosticReceipt", "diagnosticReplay", "changedOnCoordinateCorrection", "remainingMappings", "forecasts"}
    second = {"firstReceipt", "secondPlan"}
    removed = [("initialCommitment", forecasts | second | {"intervention"}), ("firstPlanCommitment", forecasts | second),
               ("secondPlanCommitment", forecasts), ("forecastCommitment", set())]
    for name, fields in removed:
        assert seal([{key: value for key, value in row.items() if key not in scored | fields} for row in rows]) == artifact[name]
    counts, outcomes = Counter(), Counter()

    def verify(world, point, marker, packet, *, diagnostic=False):
        arguments = payload(world, point, marker)
        counts[TRANSPORTS[(world + point[0]) % 2]] += 1
        if diagnostic:
            arguments["diagnostic"] = "context"
            return checked_diagnostic(packet, arguments, point[1])
        return checked(packet, arguments)

    for row in rows:
        world = row["world"]
        records = [TypedObservation(item["marker"], item["marker"], feature(*item["point"]),
                                    verify(world, item["point"], item["marker"], item["response"])) for item in row["initialRecords"]]
        first = row["intervention"]
        assert list(select_probe(row, records)) == first and first not in row["queries"]
        records.append(observed_record("isolate", first, verify(world, first, "isolate", row["firstReceipt"])))
        assert json.loads(json.dumps(second_plan(row, records))) == row["secondPlan"]
        plan = row["secondPlan"]
        assert plan["native"] not in (first, *row["queries"])
        verify(world, plan["native"], "extra-native", row["nativeReceipt"])
        coordinate = verify(world, plan["diagnostic"], "coordinate", row["diagnosticReceipt"], diagnostic=True)
        assert verify(world, plan["diagnostic"], "recheck-coordinate", row["diagnosticReplay"], diagnostic=True) == coordinate
        policies, chart = generate(world, novel=row["family"] == "novelConditions", split=SPLIT)
        assert coordinate == MAPS[chart][plan["diagnostic"][1]] and row["remainingMappings"] == 2
        for i, (point, label, packet) in enumerate(zip(row["queries"], row["labels"], row["heldRecords"], strict=True)):
            tool, cell, faults = point
            assert verify(world, point, f"held-{i}", packet) == label == policy_outcome(policies[tool], cell, faults)
            outcomes[OUTCOMES[label]] += 1
        for values in row["forecasts"].values():
            assert len(values) == len(row["labels"])
            assert all(len(vector) == len(OUTCOMES) and isclose(sum(vector), 1, abs_tol=2e-6)
                       and all(0 <= value <= 1.000002 for value in vector) for vector in values)
    assert counts == artifact["physicalCalls"] and sum(outcomes.values()) == artifact["heldRequests"]
    assert summarize(rows) == artifact["summary"]
    return {"verifiedWorlds": len(rows), "verifiedHeldRequests": sum(outcomes.values()), "physicalCalls": counts, "heldOutcomes": outcomes}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(resolve, Path(sys.argv[2])), name="Executed context normalization", structured=True, payload_model=DiagnosticSample)
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--release-commit")
        parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parents[1] / "models")
        parser.add_argument("--audit", type=Path)
        args = parser.parse_args()
        if bool(args.audit) == bool(args.release_commit):
            parser.error("Choose a release commit to run the trial or a result file to audit.")
        result = audit(json.loads(args.audit.read_text())) if args.audit else run(
            args.release_commit, args.weights, held_worlds(start=START, seed="rtm/512/held-worlds"))
        print(json.dumps(result, separators=(",", ":"), sort_keys=True))
