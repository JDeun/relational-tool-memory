"""Test typed coordinate correspondence on held native OpenAPI and MCP tools."""

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
from functools import partial
from math import isclose
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch
from rtm_aligned_failure_training import (
    MAPS,
    POLICIES,
    RUN,
    compatible,
    conditioned,
    forecast,
    generate,
    observation_tensors,
    restore,
)
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_grounded_failure_readout import restore as restore_previous
from rtm_typed_failure_training import (
    OUTCOMES,
    TypedObservation,
    feature,
    policy_outcome,
)
from rtm_typed_failure_transfer import (
    API,
    ROUTE,
    SCHEMA,
    TRANSPORTS,
    VERSION,
    Sample,
    confidence_interval,
    execute_id,
    expected_loss,
    held_worlds,
    payload,
    prepare,
    seal,
)
from rtm_typed_failure_transfer import (
    audit as audit_receipts,
)
from rtm_typed_failure_transfer import (
    resolve as native_resolve,
)

from rtm_service.versioned_execution import recover_versioned, request_identity

START = 112000
CONTROLS = ("collapsed", "events", "direct", "directFitted")


def resolve(database, **arguments):
    result = native_resolve(database, **arguments)
    receipt = result["receipt"]
    if result["classification"] != "accepted":
        receipt["failure_code"] = result["classification"]
    return {"receipt": receipt}


def checked(packet, arguments):
    assert packet.keys() == {"receipt"}
    attempt = execute_id(request_identity(arguments, {}))
    query = {"payload": arguments, "context": {}, "schema_sha256": SCHEMA}
    scope = f"typed-{arguments['world']}-{arguments['tool']}"
    receipt = recover_versioned(attempt, VERSION, lookup=lambda _: packet["receipt"], query=query, evidence_scope=scope)
    assert receipt["status"] == "completed" and ("failure_code" in receipt) == bool(receipt["outcome"])
    return OUTCOMES.index(receipt.get("failure_code", "accepted"))


def take(tools, counts, world, point, marker):
    arguments = payload(world, point, marker)
    transport = TRANSPORTS[(world + point[0]) % 2]
    counts[transport] += 1
    packet = tools[transport](arguments)
    return checked(packet, arguments), packet


def install(db, worlds):
    db.execute("CREATE TABLE policies (world INTEGER, tool INTEGER, syntax INTEGER, maximum INTEGER, first INTEGER, PRIMARY KEY (world, tool))")
    charts = {}
    for world, family in worlds.items():
        policies, charts[world] = generate(world, novel=family == "novelConditions", split="physical-holdout")
        db.executemany("INSERT INTO policies VALUES (?, ?, ?, ?, ?)", [(world, tool, *policy) for tool, policy in enumerate(policies)])
    db.commit()
    return charts


def target_weights(records, target):
    descriptors, labels, _, _ = observation_tensors(records, dtype=torch.float64)
    tools = torch.tensor([[target]])
    return conditioned(descriptors, labels, tools[:, 0], typed=True)[0], compatible(descriptors, labels, tools, typed=True)[0, 0]


def select_probe(row, records):
    mass, _ = target_weights(records, row["target"])
    states = {policy: weight for policy, weight in zip(POLICIES, mass.sum(dim=0).tolist(), strict=True) if weight > 0}
    return min(row["approved"], key=lambda point: (round(expected_loss(states, point, row["queries"]), 12), point))


def slots(model):
    aligned = getattr(model, "_aligned", None)
    return model._state_relations if aligned is None else aligned.relations


def estimate(tools, counts, models, frequencies, row, records):
    world, (tool, cell, faults) = row["world"], row["intervention"]
    observed, intervention = take(tools, counts, world, row["intervention"], "isolate")
    records = (*records, TypedObservation("isolate", "isolate", feature(tool, cell, faults), observed, "intervention"))
    descriptors = [feature(*point) for point in row["queries"]]
    requests = torch.tensor(descriptors)
    mass, local = target_weights(records, tool)
    arms = {"direct": mass.sum(dim=0), "directFitted": frequencies @ mass, "targetOnly": local.double()}
    forecasts = {name: forecast(weights, requests).tolist() for name, weights in arms.items()}
    for name, model in models.items():
        model.restore(records, 1)
        forecasts[name] = model.predict(descriptors)

    index = next((index for index, record in enumerate(records[:-1]) if record.outcome and record.descriptor[-2:] == (1, 1)), None)
    changed = dict.fromkeys(models, False)
    if index is None:
        confirmed, replay = take(tools, counts, world, row["intervention"], "recheck-isolate")
        assert confirmed == observed
    else:
        source = records[index]
        old_slots = {name: slots(model).clone() for name, model in models.items()}
        for name, model in models.items():
            model.correct(replace(source, outcome=3 - source.outcome))
            changed[name] = model.predict(descriptors) != forecasts[name]
        assert not changed["collapsed"] and torch.equal(slots(models["collapsed"]), old_slots["collapsed"])
        point = row["initialRecords"][index]["point"]
        confirmed, replay = take(tools, counts, world, point, "recheck-class")
        assert confirmed == source.outcome
        for name, model in models.items():
            model.correct(source)
            assert torch.equal(slots(model), old_slots[name]) and model.predict(descriptors) == forecasts[name]
    return {**row, "interventionReceipt": intervention, "correctionIndex": index, "replayReceipt": replay,
            "forecasts": forecasts, "changedOnTypeCorrection": changed}, mass


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        scores = {}
        for name, forecasts in {**row["forecasts"], "oracleMap": row["oracleMapForecast"]}.items():
            scores[name] = mean(sum((value - int(label == index))**2 for index, value in enumerate(p)) / 2
                                for label, p in zip(row["labels"], forecasts, strict=True))
        for group in ("all", row["family"], row["validator"], row["transport"], row["targetOrder"], f"target-{row['target']}"):
            groups[group].append(scores)
    scores = {group: {name: mean(row[name] for row in cases) for name in cases[0]} for group, cases in groups.items()}
    gains = {name: scores["all"][name] - scores["all"]["typed"] for name in CONTROLS}
    intervals = {name: confidence_interval([score[name] - score["typed"] for score in groups["all"]]) for name in CONTROLS}
    worst = max(score["typed"] - score[name] for group, score in scores.items() if group != "all" for name in CONTROLS)
    return {"scores": scores, "candidate": {"gains": gains, "intervals": intervals, "worstGroupRegression": worst,
            "accepted": min(gains.values()) >= .01 and min(value[0] for value in intervals.values()) > 0 and worst <= .005},
            "typeCorrections": sum(row["correctionIndex"] is not None for row in rows),
            "changedOnTypeCorrection": {name: sum(row["changedOnTypeCorrection"][name] for row in rows)
                                        for name in rows[0]["changedOnTypeCorrection"]}}


def run(release, weights, worlds):
    torch.set_num_threads(1)
    models, metadata = restore(weights)
    previous, prior_run = restore_previous(weights)
    models["unmapped509"] = previous["typed"]
    frequencies = torch.tensor(metadata["mappingFrequencyWeights"], dtype=torch.float64)
    counts = Counter()
    with TemporaryDirectory(prefix="rtm-aligned-failure-") as directory:
        database = Path(directory) / "policy.sqlite"
        with closing(sqlite3.connect(database)) as db:
            charts = install(db, worlds)
            with (http_tool(partial(resolve, database), published=API, endpoint=ROUTE, structured=True) as http,
                  mcp_tool(__file__, arguments=(str(database),), structured=True) as mcp):
                tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
                initial = [prepare(tools, counts, world, take_records=take) for world in worlds]
                first = seal([row for row, *_ in initial])
                planned = [({**row, "intervention": select_probe(row, records)}, records) for row, _, records in initial]
                plan = seal([row for row, _ in planned])
                estimated = [estimate(tools, counts, models, frequencies, row, records) for row, records in planned]
                rows = [row for row, _ in estimated]
                sealed = seal(rows)
                for row, mass in estimated:
                    world, tool = row["world"], row["target"]
                    actual = [take(tools, counts, world, point, f"held-{i}") for i, point in enumerate(row["queries"])]
                    row["labels"], row["heldRecords"] = map(list, zip(*actual, strict=True))
                    chart = charts[world]
                    row["oracleMap"] = list(MAPS[chart])
                    row["oracleMapForecast"] = forecast(mass[chart], torch.tensor([feature(*point) for point in row["queries"]])).tolist()
                    row["family"] = worlds[world]
                    row["validator"] = "json-jsonschema" if world // 2 % 2 else "csv-sqlite"
                    row["transport"] = TRANSPORTS[(world + tool) % 2]
                    priority, = db.execute("SELECT first FROM policies WHERE world=? AND tool=?", (world, tool)).fetchone()
                    row["targetOrder"] = f"first-{OUTCOMES[priority]}"
    return {"run": RUN, "releaseCommit": release, "training": metadata, "previousRun": prior_run,
            "worlds": len(rows), "heldRequests": sum(len(row["labels"]) for row in rows), "physicalCalls": counts,
            "initialCommitment": first, "planCommitment": plan, "forecastCommitment": sealed,
            "summary": summarize(rows), "rows": rows}


def audit(artifact):
    evidence = audit_receipts(artifact, runs=(RUN,), check=checked, scored_fields=("oracleMap", "oracleMapForecast"))
    assert summarize(artifact["rows"]) == artifact["summary"]
    for row in artifact["rows"]:
        world = row["world"]
        records = [TypedObservation(item["marker"], item["marker"], feature(*item["point"]),
                                    checked(item["response"], payload(world, item["point"], item["marker"])))
                   for item in row["initialRecords"]]
        assert list(select_probe(row, records)) == row["intervention"]
        policies, chart = generate(world, novel=row["family"] == "novelConditions", split="physical-holdout")
        assert row["oracleMap"] == list(MAPS[chart])
        assert row["labels"] == [policy_outcome(policies[tool], cell, faults) for tool, cell, faults in row["queries"]]
        for forecasts in (*row["forecasts"].values(), row["oracleMapForecast"]):
            assert len(forecasts) == len(row["labels"])
            assert all(len(vector) == len(OUTCOMES) and isclose(sum(vector), 1, abs_tol=2e-6)
                       and all(0 <= p <= 1.000002 for p in vector) for vector in forecasts)
    return evidence


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(resolve, Path(sys.argv[2])), name="Typed correspondence validator", structured=True, payload_model=Sample)
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--release-commit")
        parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parents[1] / "models")
        parser.add_argument("--audit", type=Path)
        args = parser.parse_args()
        if bool(args.audit) == bool(args.release_commit):
            parser.error("Choose a release commit to run the trial or a result file to audit.")
        result = audit(json.loads(args.audit.read_text())) if args.audit else run(
            args.release_commit, args.weights, held_worlds(start=START, seed="rtm/511/held-worlds"))
        print(json.dumps(result, separators=(",", ":"), sort_keys=True))
