"""Hold real evidence fixed and rename its capability in a frozen model."""

import argparse
from contextlib import closing
from dataclasses import replace
from hashlib import file_digest
import json
from math import fsum
from pathlib import Path
import sqlite3
from statistics import mean
from tempfile import TemporaryDirectory
from time import monotonic

import torch

from rtm_model.discovery import Discovery, Evidence
from rtm_model.memory import CAPABILITIES, Observation
from rtm_model.qwen import PersistentRTM
from rtm_model.schema_relation import RelationProjection
from rtm_schema_relation_projection import declaration, http_tool, mcp_tool


def capture(name, transport, capability):
    schema, execute, acquire, _ = transport
    config, rows, payloads = declaration(name, transport, capability)
    points = [schema.measure(payload, context={}) for payload in payloads]
    raw = Discovery(points, compound=True)
    seen = set()
    for point, row in enumerate(rows):
        if row["bad"] and not row["override"] and not row["batch"]:
            raw.observe(f"seed-{point}", Evidence(point, execute(payloads[point])))
            seen.add(point)
    assert raw.needs_measurement()
    policy = acquire("policy")
    field = ("instrument", "policy")
    measured = [{**point, field: policy[row["profile"]]} for point, row in zip(points, rows, strict=True)]
    logic = Discovery(measured, compound=True, read_only=(field,))
    for identity, record in raw.evidence:
        logic.observe(identity, record)
    while (plan := logic.plan()) is not None:
        point = plan.point
        logic.record(f"probe-{point}", plan, execute(payloads[point]))
        seen.add(point)
    projection = RelationProjection.load(config["relation_projection"])
    history = [Observation(identity, "intervention-worker" if record.kind == "intervention"
                           else f"bootstrap-{rows[record.point]['profile']}", projection.descriptor(measured[record.point]),
                           record.rejected, record.kind) for identity, record in logic.evidence]
    held = sorted(set(range(len(rows))) - seen)
    queries = [projection.descriptor(measured[index]) for index in held]
    labels = [execute(payloads[index]) for index in held]
    control = [logic.forecast(index) for index in held]
    assert control == labels and len(history) == 11 and len(held) == 21
    return history, queries, labels, control


def renamed(descriptor, index):
    return (*(int(i == index) for i in range(CAPABILITIES)), *descriptor[CAPABILITIES:])


def intervene(reader, history, queries):
    raw, decoded = [], []
    for index in range(CAPABILITIES):
        rows = [replace(row, descriptor=renamed(row.descriptor, index)) for row in history]
        reader.memory.replace_observations(rows)
        requested = [renamed(query, index) for query in queries]
        unique = tuple(dict.fromkeys(requested))
        with torch.inference_mode():
            queries_tensor, values, supported = reader.memory.scores(unique)
            assert supported.all()
            translated = reader.read_qwen(queries_tensor, values).tolist()
        by_query = dict(zip(unique, values.tolist(), strict=True))
        by_decoded = dict(zip(unique, translated, strict=True))
        raw.append([by_query[query] for query in requested])
        decoded.append([by_decoded[query] for query in requested])
    return raw, decoded


def ensemble(arms):
    return [fsum(values) / len(values) for values in zip(*arms, strict=True)]


def summarize(raw, decoded, labels, control, original):
    def brier(values):
        return mean((prediction - label)**2 for prediction, label in zip(values, labels, strict=True))

    def flips(arms):
        return sum(len({value >= .5 for value in values}) > 1 for values in zip(*arms, strict=True))

    def wrong(values):
        return sum(int(prediction >= .5) != label for prediction, label in zip(values, labels, strict=True))

    return {"heldout": len(labels), "positives": sum(labels), "rawBrierByIndex": list(map(brier, raw)),
            "qwenBrierByIndex": list(map(brier, decoded)), "qwenWrongByIndex": list(map(wrong, decoded)),
            "rawSwitchedDecisions": flips(raw), "qwenSwitchedDecisions": flips(decoded),
            "rawEnsembleBrier": brier(ensemble(raw)), "qwenEnsembleBrier": brier(ensemble(decoded)),
            "qwenEnsembleWrong": wrong(ensemble(decoded)), "originalIndex": original,
            "structuralBrier": brier(control), "raw": raw, "qwen": decoded, "labels": labels}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    reader = PersistentRTM.load(args.checkpoint, args.weights, scope="capability-counterfactual", warmup=False)
    control = reader.decode_schema_outcomes()
    with TemporaryDirectory(prefix="rtm-capability-342-") as tmp:
        database = Path(tmp) / "policy.sqlite3"
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("CREATE TABLE profile(name TEXT PRIMARY KEY, strict INTEGER, theme INTEGER)")
            db.executemany("INSERT INTO profile VALUES (?, ?, ?)", [("idle", 0, 7), ("work", 1, 7)])
        with http_tool(database) as http, mcp_tool(database) as mcp:
            reports = {}
            for capability, (name, transport) in enumerate((("openapi", http), ("mcp", mcp))):
                rows, queries, labels, structural = capture(name, transport, capability)
                raw, decoded = intervene(reader, rows, queries)
                reports[name] = summarize(raw, decoded, labels, [control[value] for value in structural], capability)
                assert ensemble(decoded) == ensemble(decoded[1:] + decoded[:1])
            same = all(reports["openapi"][kind] == reports["mcp"][kind] for kind in ("raw", "qwen", "labels"))
    passed = same and all(reports[name]["qwenBrierByIndex"][arm] - reports[name]["qwenEnsembleBrier"] >= .02
                          and reports[name]["qwenEnsembleBrier"] - reports[name]["structuralBrier"] <= .02
                          for arm, name in enumerate(("openapi", "mcp")))
    with args.weights.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    print(json.dumps({"run": 342, "decision": "keep" if passed else "discard", "sameAcrossTransports": same,
                      "weightsSha256": digest, "reports": reports, "seconds": monotonic() - started,
                      "approvedCustomerCases": 0}, indent=2))


if __name__ == "__main__":
    main()
