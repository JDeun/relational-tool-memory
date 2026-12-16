"""Qualify joint Qwen inference through new physical providers and the durable service."""

import argparse
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from secrets import token_hex
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Literal

import rtm_grouped_memory_training as grouped
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field
from rtm_matched_route_revalidation import persistent_http_tool
from rtm_hypothesis_retention_mixed_load import WINDOWS, WINDOW, mixed
from rtm_schema_release import serve
from rtm_schema_versioned_hypothesis_retention import BoundTrial
from rtm_unlogged_conditions import brier

from rtm_model.tool_schema import ToolSchema
from rtm_service.ledger import canonical
from rtm_service.versioned_execution import request_identity

RUN = 621
VERSION = "supplier-2026-12"
ENDPOINT = "/check"
CHANNELS = {"http": ("inspection-band", "clearance"), "mcp": ("holding-lane", "review-mode")}
ALIASES = {"http": ("서항문", "Öst", "Sur", "北区门"), "mcp": ("W07", "港区南", "Ét3", "남부서")}
CUBE_CHANNELS = {"http": (*CHANNELS["http"], "queue-window"), "mcp": (*CHANNELS["mcp"], "audit-route")}
CUBE_ALIASES = {"http": (*ALIASES["http"], "섬터문", "Rua", "Ürb", "南倉門"),
                "mcp": (*ALIASES["mcp"], "U09", "西通り", "Oue", "중앙동")}
CONDITION_BOUNDARY = 4
SCOPES = {"http": "manifest-check", "mcp": "queue-check"}
PATHS = {"http": (("shipment", "class"), ("tests", "extra")),
         "mcp": (("family",), ("envelope", "stress"))}
CONTEXT_PATHS = {"http": ("facility", "queueDepth"), "mcp": ("worker", "bufferUse")}


class Protocol(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: Literal["snapshot", "execute"]
    payload: dict
    context: dict = Field(default_factory=dict)
    version: str = VERSION
    attempt: str = ""


def object_type(**properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


INTEGER = {"type": "integer", "minimum": 0}
BIT = {"type": "integer", "minimum": 0, "maximum": 1}
SCHEMAS = {"http": object_type(shipment=object_type(zone={"type": "string"}, **{"class": INTEGER}),
                               tests=object_type(extra=BIT, serial=INTEGER)),
           "mcp": object_type(envelope=object_type(queue={"type": "string"}, stress=BIT), family=INTEGER,
                              batch=object_type(sequence=INTEGER))}
PROTOCOL_API = {"openapi": "3.1.0", "info": {"title": "Supplier shipment validation", "version": "1"},
                "paths": {ENDPOINT: {"post": {"requestBody": {"content": {"application/json": {
                    "schema": Protocol.model_json_schema()}}}}}}}


def signer(role):
    key = sha256(f"rtm/621/fixture-only/{role}".encode()).digest()
    return Ed25519PrivateKey.from_private_bytes(key)


def initialize_provider(database, *, mask=6):
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("CREATE TABLE attempts(id TEXT PRIMARY KEY, request_sha TEXT, response TEXT)")
        db.execute("CREATE TABLE checked(items INTEGER, maximum INTEGER, CHECK(items <= maximum))")
        db.execute("CREATE TABLE policy(version TEXT NOT NULL, mask INTEGER NOT NULL)")
        db.execute("INSERT INTO policy VALUES (?, ?)", (VERSION, mask))


def signed_receipt(role, receipt):
    return {"receipt": receipt, "signature": signer(role).sign(canonical(receipt).encode()).hex()}


def provider(database, role, *, operation, payload, context=None, version=VERSION, attempt="", cube=False,
             request_condition=None, request_conditions=None, context_condition=False, compound_condition=None):
    assert Draft202012Validator(SCHEMAS[role]).is_valid(payload)
    label, bad = ((payload["shipment"]["zone"], payload["tests"]["extra"]) if role == "http" else
                  (payload["envelope"]["queue"], payload["envelope"]["stress"]))
    aliases = (CUBE_ALIASES if cube else ALIASES)[role]
    channels = (CUBE_CHANNELS if cube else CHANNELS)[role]
    index = aliases.index(label)
    context = context or {}
    request_sha = request_identity(payload, context)
    with closing(sqlite3.connect(database)) as db, db:
        if operation == "snapshot":
            active, = db.execute("SELECT version FROM policy").fetchone()
            tags = tuple((index >> bit) & 1 for bit in reversed(range(len(channels))))
            return {"policy_version": active, "measurements": dict(zip(channels, tags, strict=True))}
        assert len(attempt) == 64
        db.execute("BEGIN IMMEDIATE")
        previous = db.execute("SELECT request_sha, response FROM attempts WHERE id = ?", (attempt,)).fetchone()
        if previous:
            saved = json.loads(previous[1])
            if previous[0] == request_sha and saved["receipt"]["policy_version"] == version:
                return saved
            return signed_receipt(role, {"status": "attempt_conflict"})
        active, mask = db.execute("SELECT version, mask FROM policy").fetchone()
        if version != active:
            return signed_receipt(role, {"status": "policy_changed", "attempt": attempt, "policy_version": active})
        if request_conditions is not None:
            request_condition = request_conditions[active]
        if compound_condition is not None:
            rule, payload_cut, context_cut, profile = compound_condition
            group, field = CONTEXT_PATHS[role]
            sequence = payload["tests"]["serial"] if role == "http" else payload["batch"]["sequence"]
            low_payload, low_context = sequence < payload_cut, context[group][field] < context_cut
            matches = not low_payload and low_context if rule == "and" else low_payload ^ low_context
            mask ^= int(matches) << profile
        elif request_condition is not None:
            boundary, profile = request_condition
            if context_condition:
                group, field = CONTEXT_PATHS[role]
                sequence = context[group][field]
            else:
                sequence = payload["tests"]["serial"] if role == "http" else payload["batch"]["sequence"]
            if sequence >= boundary:
                mask ^= 1 << profile
        maximum = 1 if mask & (1 << index) else 3
        if role == "http":
            validation = Draft202012Validator({"type": "array", "minItems": 4 - maximum})
            rejected = int(not validation.is_valid([0] * (3 - bad)))
        else:
            try:
                db.execute("INSERT INTO checked (items, maximum) VALUES (?, ?)", (1 + bad, maximum))
            except sqlite3.IntegrityError:
                rejected = 1
            else:
                rejected = 0
        receipt = {"attempt": attempt, "request_sha256": request_sha, "status": "completed", "policy_version": version,
                   "outcome": rejected, "scope": SCOPES[role]}
        signed = signed_receipt(role, receipt)
        db.execute("INSERT INTO attempts VALUES (?, ?, ?)", (attempt, request_sha, json.dumps(signed)))
        return signed


def declaration(role, *, cube=False, replicas=6, context_condition=False):
    schema = ToolSchema(SCHEMAS[role])
    profiles = (CUBE_ALIASES if cube else ALIASES)[role]
    channels = (CUBE_CHANNELS if cube else CHANNELS)[role]
    assert len({len(alias) for alias in profiles}) == 1
    rows = [{"profile": alias, "bad": bad, "batch": replica, "kind": 0}
            for alias, bad, replica in product(profiles, range(2), range(replicas))]
    if role == "http":
        payloads = [{"shipment": {"zone": row["profile"], "class": 0},
                     "tests": {"extra": row["bad"], "serial": row["batch"]}} for row in rows]
    else:
        payloads = [{"envelope": {"queue": row["profile"], "stress": row["bad"]},
                     "family": 0, "batch": {"sequence": row["batch"]}} for row in rows]
    capability, tested = PATHS[role]
    points = [{"payload": args, "context": {}} for args in payloads]
    if context_condition:
        group, field = CONTEXT_PATHS[role]
        for point, row in zip(points, rows, strict=True):
            point["context"] = {group: {field: row["batch"]}}
            if role == "http":
                point["payload"]["tests"]["serial"] = row["batch"] % 2
            else:
                point["payload"]["batch"]["sequence"] = row["batch"] % 2
    definition = {"name": SCOPES[role], "schema": schema.document, "compound": True,
                  "points": points,
                  "instrumentation": {"purpose": "Read current resource limits before previewing a supplier operation.",
                                      "channels": {name: f"Read current supplier control {name}." for name in channels}},
                  "relation_projection": {"capability": ["value", "request", *capability],
                                          "input": ["value", "request", *tested],
                                          "contexts": [["instrument", "*"], ["instrument", "*"]]},
                  "hypothesis_prior": {"one-context": .25, "conjunction": .50, "exclusive": .25},
                  "joint_hypothesis_readout": True, "bind_policy_version": True,
                  "require_versioned_measurements": True, "require_execution_receipts": True,
                  "require_correction_receipts": True}
    return (definition, rows, payloads), schema


def provider_adapter(role, schema, calls, *, cube=False):
    signed_checks = set()
    public_key = signer(role).public_key()

    def conditional(query, version, attempt):
        packet = calls({"operation": "execute", "payload": query["payload"], "context": query.get("context", {}),
                        "version": version, "attempt": attempt})
        receipt = packet["receipt"]
        public_key.verify(bytes.fromhex(packet["signature"]), canonical(receipt).encode())
        signed_checks.add(attempt)
        return receipt

    tool = (schema, None, None, (CUBE_CHANNELS if cube else CHANNELS)[role], ())
    return (tool, lambda query: calls({"operation": "snapshot", "payload": query["payload"], "context": query.get("context", {})}),
            conditional, None), signed_checks


def read_all(arm, points):
    return {point: arm.predict(point) for point in points}


class SupplierTrial(BoundTrial):
    def record(self, identity, kind, **data):
        if kind == "measure":
            identity = f"{identity}-{self.revision}"
        return super().record(identity, kind, **data)


def validate_held(arm):
    arm.run_plan()
    held = sorted(set(range(len(arm.rows))) - arm.touched)
    assert len(held) >= 12 and arm.probes
    forecasts = read_all(arm, held)
    assert all(reply["status"] == "tentative" for reply in forecasts.values())
    structural = {point: arm.predict(point, "forecast") for point in held}
    truth = {point: arm.execute_point(point) for point in held}
    assert all(int(forecasts[i]["probability"] >= .5) == truth[i] for i in held)
    return forecasts, {"held": len(held), "interventions": len(arm.probes),
                       "joint": brier([forecasts[point]["probability"] for point in held], list(truth.values())),
                       "structural": brier([structural[point].get("probability") for point in held], list(truth.values()))}


def stop(process):
    process.kill()
    assert process.wait(timeout=20) < 0


def run(checkpoint, weights, release, *, mixed_load=False):
    with TemporaryDirectory(prefix="rtm-joint-service-") as folder, ExitStack() as resources:
        root = Path(folder)
        databases = {role: root / f"{role}.sqlite" for role in SCOPES}
        for db_path in databases.values():
            initialize_provider(db_path)
        endpoints = {"http": resources.enter_context(persistent_http_tool(publication=PROTOCOL_API, endpoint=ENDPOINT,
                                                                           provider=partial(provider, databases["http"], "http"))),
                     "mcp": resources.enter_context(grouped.mcp_tool(__file__, arguments=(str(databases["mcp"]),), structured=True))}
        cases = {role: declaration(role) for role in SCOPES}
        clients = {role: provider_adapter(role, schema, endpoints[role]) for role, (_, schema) in cases.items()}
        viewer, executor = token_hex(24), token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        manifest, database = root / "scopes.json", root / "ledger.sqlite"
        manifest.write_text(json.dumps({"scopes": [case[0] for case, _ in cases.values()]}))
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(arg for name in SCOPES.values() for arg in ("--versioned-execution-scope", name)))
        workload = None
        with serve(root, options, database, viewer, executor, startup_timeout=280) as (process, read, write):
            arms = {role: SupplierTrial(read, write, clients[role][0], case) for role, (case, _) in cases.items()}
            qualified = {role: validate_held(arm) for role, arm in arms.items()}
            if mixed_load:
                started = datetime.now(timezone.utc).isoformat()
                performance, _ = mixed(arms, {role: values for role, (values, _) in qualified.items()}, executor)
                completed = datetime.now(timezone.utc).isoformat()
                accepted = all(report["mismatches"] == 0 and all(window["accepted"] for window in report["windows"])
                               for report in performance.values())
                with closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as db:
                    journal_mode = db.execute("PRAGMA journal_mode").fetchone()[0]
                workload = {"accepted": accepted, "startedUTC": started, "completedUTC": completed,
                            "windowSeconds": WINDOW, "windows": WINDOWS, "sqlite": sqlite3.sqlite_version,
                            "journalMode": journal_mode, "scopes": performance}
                for role, (values, report) in qualified.items():
                    updated = {index: {**reply, "revision": arms[role].revision} for index, reply in values.items()}
                    assert read_all(arms[role], updated) == updated
                    qualified[role] = (updated, report)
            main, unrelated = arms["http"], arms["mcp"]
            expected = qualified["http"][0]
            other = qualified["mcp"][0]
            instrument = main.channels[0]
            reading = main.measured.pop(instrument)
            main.record("withdraw-supplier-instrument", "unmeasure", instrument=instrument)
            withdrawn = read_all(main, expected)
            assert all(reply["status"] == "abstained" for reply in withdrawn.values())
            assert read_all(unrelated, other) == other
            stop(process)
        with serve(root, options, database, viewer, executor, startup_timeout=280) as (process, read, write):
            for arm in arms.values():
                arm.reads, arm.writes = read, write
            assert read_all(main, expected) == withdrawn and read_all(unrelated, other) == other
            main.acquire()
            assert main.measured[instrument] == reading
            target = main.probes[-1]
            outcome = main.execute_point(target["point"])
            receipt = main.receipts[target["point"]]
            assert outcome == target["rejected"]
            main.record("missing-correction-receipt", "correct", target=target["event_id"], rejected=outcome, expect=409)
            main.record(receipt["attempt"], "correct", target=target["event_id"], rejected=outcome, receipt=receipt)
            restored = read_all(main, expected)
            assert restored == {index: {**value, "revision": main.revision} for index, value in expected.items()}
            assert read_all(unrelated, other) == other
            stop(process)
        with serve(root, options, database, viewer, executor, startup_timeout=280) as (_, read, write):
            for arm in arms.values():
                arm.reads, arm.writes = read, write
            assert read_all(main, expected) == restored and read_all(unrelated, other) == other
        audit = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema",
                                                    "--db", database, *common], timeout=280))
        assert audit == {arm.name: arm.revision for arm in arms.values()}
        result = {"run": RUN, "release": release, "suppliers": {role: report for role, (_, report) in qualified.items()},
                  "schemaDigests": {role: schema.digest for role, (_, schema) in cases.items()},
                  "auditedRevisions": audit, "verifiedSupplierSignatures": {role: len(evidence) for role, (_, evidence) in clients.items()},
                  "withdrawnForecasts": len(withdrawn), "restoredForecasts": len(restored), "isolatedForecasts": len(other),
                  "coldRestarts": 2, "restoredAfterRestart": True}
        if workload is not None:
            result.update(run=622, mixedLoad=workload)
        return result


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        flags = argparse.ArgumentParser()
        flags.add_argument("--cube", action="store_true")
        flags.add_argument("--request-condition", type=int, nargs=2)
        flags.add_argument("--context-condition", action="store_true")
        flags.add_argument("--compound-condition", nargs=4)
        options = flags.parse_args(sys.argv[3:])
        compound_condition = None
        if options.compound_condition:
            operator, *values = options.compound_condition
            assert operator in ("and", "xor")
            compound_condition = (operator, *map(int, values))
        grouped.stdio(partial(provider, Path(sys.argv[2]), "mcp", cube=options.cube,
                              request_condition=options.request_condition, context_condition=options.context_condition,
                              compound_condition=compound_condition),
                      name="Supplier queue validation", structured=True, payload_model=Protocol)
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--checkpoint", type=Path, required=True)
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--release", required=True)
        parser.add_argument("--mixed-load", action="store_true")
        args = parser.parse_args()
        print(json.dumps(run(args.checkpoint, args.weights, args.release, mixed_load=args.mixed_load), sort_keys=True, indent=2))
