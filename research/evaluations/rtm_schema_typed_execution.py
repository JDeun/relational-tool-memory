"""Exercise receipt-backed failure types through native tools and the product API."""

import argparse
import json
import secrets
import sqlite3
import subprocess
import sys
from contextlib import closing, contextmanager
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import BaseModel
from qwen35_checkpoint import FILES, REVISION
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_schema_release import API, append, event, serve
from rtm_typed_failure_training import OUTCOMES, digest
from rtm_typed_failure_transfer import PROFILES, check_native

from rtm_model.tool_schema import ToolSchema
from rtm_service.ledger import Ledger
from rtm_service.versioned_execution import recover_versioned, request_identity

SCOPES = {"http-csv": ("http", 0), "http-json": ("http", 2), "mcp-csv": ("mcp", 0), "mcp-json": ("mcp", 2)}
VERSION, NEXT = "validators-1", "validators-2"
ROUTE = "/validate-sample"
FAULTS = (0, 1, 2, 1, 2, 1)


class Sample(BaseModel):
    sample: int


class ProviderCall(BaseModel):
    operation: Literal["execute", "lookup"]
    scope: Literal["http-csv", "http-json", "mcp-csv", "mcp-json"]
    sample: int
    version: str
    attempt: str


PROVIDER_API = {"openapi": "3.1.0", "info": {"title": "Native read-only validation", "version": "1"},
                "paths": {ROUTE: {"post": {"requestBody": {"content": {
                    "application/json": {"schema": ProviderCall.model_json_schema()}}}}}}}
SCHEMA = ToolSchema(Sample.model_json_schema())


def provider_db(path, *, scopes=SCOPES, faults=FAULTS):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE policy (scope TEXT PRIMARY KEY, version TEXT NOT NULL)")
        db.execute("CREATE TABLE samples (scope TEXT, sample INTEGER, defects INTEGER, PRIMARY KEY (scope, sample))")
        db.execute("CREATE TABLE executions (attempt TEXT PRIMARY KEY, scope TEXT, receipt TEXT NOT NULL)")
        for scope in scopes:
            db.execute("INSERT INTO policy VALUES (?, ?)", (scope, VERSION))
            db.executemany("INSERT INTO samples VALUES (?, ?, ?)", [(scope, i, defects) for i, defects in enumerate(faults)])


def execute(path, *, operation, scope, sample, version, attempt, scopes=SCOPES):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE" if operation == "execute" else "BEGIN")
        found = db.execute("SELECT receipt FROM executions WHERE attempt=? AND scope=?", (attempt, scope)).fetchone()
        if operation == "lookup":
            return {"receipt": None if found is None else json.loads(found[0])}
        current, = db.execute("SELECT version FROM policy WHERE scope=?", (scope,)).fetchone()
        if current != version:
            return {"receipt": {"attempt": attempt, "policy_version": current, "status": "policy_changed"}}
        request = request_identity({"sample": sample}, {})
        if found is not None:
            receipt = json.loads(found[0])
            assert (receipt["request_sha256"], receipt["policy_version"]) == (request, current)
            return {"receipt": receipt}
        defects, = db.execute("SELECT defects FROM samples WHERE scope=? AND sample=?", (scope, sample)).fetchone()
        world = scopes[scope][1]
        label = check_native(db, world, PROFILES[0], defects, (15, 15, 1 + world // 2))
        receipt = {"attempt": attempt, "request_sha256": request, "scope": scope, "policy_version": current,
                   "status": "completed", "outcome": int(label != 0)}
        if label:
            receipt["failure_code"] = OUTCOMES[label]
        db.execute("INSERT INTO executions VALUES (?, ?, ?)", (attempt, scope, json.dumps(receipt, sort_keys=True)))
        return {"receipt": receipt}


@contextmanager
def providers(path):
    with (http_tool(partial(execute, path), published=PROVIDER_API, endpoint=ROUTE, structured=True) as http,
          mcp_tool(__file__, arguments=(str(path),), structured=True) as mcp):
        yield {"http": http, "mcp": mcp}


def token(scope, purpose):
    return sha256(f"rtm/510/{scope}/{purpose}".encode()).hexdigest()


def query(point):
    return {"payload": {"sample": point}, "context": {}, "schema_sha256": SCHEMA.digest}


def actual(tools, scope, point, purpose, *, lookup=False, scopes=SCOPES):
    provider, _ = scopes[scope]
    attempt = token(scope, purpose)
    args = {"scope": scope, "sample": point, "version": VERSION, "attempt": attempt}
    packet = tools[provider]({"operation": "execute", **args})
    if lookup:
        packet = tools[provider]({"operation": "lookup", **args})
    return recover_versioned(attempt, VERSION, lookup=lambda _: packet["receipt"], query=query(point), evidence_scope=scope)


def defects(path, scope, point, value):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE samples SET defects=? WHERE scope=? AND sample=?", (value, scope, point))


def observed(writer, scope, point, *, version=VERSION):
    status, data = writer.request("POST", f"{API}/{scope}/execution-outcome", {"point": point, "policy_version": version})
    assert status == 200, (status, data)
    return data


def binary(writer, scope, point, purpose):
    status, data = writer.request("POST", f"{API}/{scope}/versioned-forecast", {
        "policy_version": VERSION, "attempt": token(scope, purpose), "forecast": query(point)})
    assert status == 200 and data["status"] == "predicted", (status, data)
    return data["probability"]


def execution_event(receipt, revision, kind, **fields):
    return event(SCHEMA, receipt["attempt"], revision, kind, rejected=receipt["outcome"],
                 policy_version=receipt["policy_version"], receipt=receipt, **fields)


def seed(tools, database, reader, writer, scope):
    append(writer, scope, event(SCHEMA, "epoch", 0, "policy_epoch", policy_version=VERSION))
    assert observed(writer, scope, 5) == {"revision": 1, "status": "abstained"}
    assert reader.request("POST", f"{API}/{scope}/execution-outcome", {"point": 0, "policy_version": VERSION})[0] == 401
    accepted = actual(tools, scope, 0, "accepted")
    limit = actual(tools, scope, 2, "limit", lookup=True)
    assert accepted["outcome"] == 0 and "failure_code" not in accepted and limit["failure_code"] == "limit"
    append(writer, scope, execution_event(accepted, 1, "observe", point=0))
    append(writer, scope, execution_event(limit, 2, "observe", point=2))
    status, plan = writer.request("GET", f"{API}/{scope}/probe")
    assert status == 200 and plan["revision"] == 3 and plan["plan"]["point"] == 1, (status, plan)
    syntax = actual(tools, scope, 1, "approved-probe")
    probe = execution_event(syntax, 3, "probe", point=1, plan_sha256=plan["plan"]["plan_sha256"])
    append(writer, scope, probe)
    assert append(writer, scope, probe, expected=200) == {"revision": 4, "replayed": True}
    first = [observed(writer, scope, point) for point in (0, 1, 2, 5)]
    assert first == [{"revision": 4, "status": "observed", "outcome": 0},
                     {"revision": 4, "status": "observed", "outcome": 1, "failure_code": "syntax"},
                     {"revision": 4, "status": "observed", "outcome": 1, "failure_code": "limit"},
                     {"revision": 4, "status": "abstained"}]
    initial_binary = binary(writer, scope, 1, "before-type-correction")
    assert initial_binary >= .5
    defects(database, scope, 1, 2)
    rerun = actual(tools, scope, 1, "same-request-correction", lookup=True)
    assert rerun["request_sha256"] == syntax["request_sha256"] and rerun["failure_code"] == "limit"
    correct = execution_event(rerun, 4, "correct", target=syntax["attempt"])
    without_receipt = {key: value for key, value in correct.items() if key != "receipt"}
    bad = (
        (without_receipt, "execution_receipt_required"),
        ({**correct, "target": limit["attempt"]}, "execution_receipt_conflict"),
        ({**correct, "receipt": {**rerun, "scope": "another-scope"}}, "execution_receipt_conflict"),
        ({**correct, "receipt": {**rerun, "policy_version": NEXT}}, "execution_receipt_conflict"),
        ({**correct, "receipt": {**rerun, "failure_code": "other"}}, "execution_failure_code_conflict"),
        ({**correct, "event_id": syntax["attempt"], "receipt": syntax}, "event_conflict"),
    )
    for forged, code in bad:
        assert append(writer, scope, forged, expected=409)["error"] == code
    append(writer, scope, correct)
    assert observed(writer, scope, 1)["failure_code"] == "limit"
    assert binary(writer, scope, 1, "after-type-correction") == initial_binary
    defects(database, scope, 2, 1)
    conflict = actual(tools, scope, 2, "same-request-conflict")
    append(writer, scope, execution_event(conflict, 5, "observe", point=2))
    assert observed(writer, scope, 2) == {"revision": 6, "status": "abstained"}
    assert binary(writer, scope, 2, "during-type-conflict") == initial_binary
    append(writer, scope, event(SCHEMA, "withdraw-conflict", 6, "retract", target=conflict["attempt"], policy_version=VERSION))
    kept = [observed(writer, scope, point) for point in (0, 1, 2, 5)]
    assert kept[2]["failure_code"] == "limit"
    return {"initial": first, "afterCorrection": kept, "original": syntax,
            "checkReceipts": [accepted, limit, rerun, conflict], "rejectedWrites": [code for _, code in bad]}, initial_binary


def restart(tools, database, writer, scope, report, initial_binary):
    assert [observed(writer, scope, point) for point in (0, 1, 2, 5)] == report["afterCorrection"]
    provider, _ = SCOPES[scope]
    old = report["original"]
    saved = tools[provider]({"operation": "lookup", "scope": scope, "sample": 1, "version": VERSION, "attempt": old["attempt"]})
    assert saved["receipt"] == old
    defects(database, scope, 1, 1)
    restored = actual(tools, scope, 1, "independent-restoration", lookup=True)
    append(writer, scope, execution_event(restored, 7, "correct", target=old["attempt"]))
    assert observed(writer, scope, 1) == {"revision": 8, "status": "observed", "outcome": 1, "failure_code": "syntax"}
    assert binary(writer, scope, 1, "restored-binary-forecast") == initial_binary
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("UPDATE policy SET version=? WHERE scope=?", (NEXT, scope))
    append(writer, scope, event(SCHEMA, "next-epoch", 8, "policy_epoch", policy_version=NEXT))
    for version in (VERSION, NEXT):
        assert observed(writer, scope, 1, version=version) == {"revision": 9, "status": "abstained"}
    assert append(writer, scope, execution_event(restored, 7, "correct", target=old["attempt"]), expected=200) == {
        "revision": 8, "replayed": True}
    return {**report, "restoredReceipt": restored, "binaryForecastInvariant": True, "binaryProbability": initial_binary,
            "oldAndNewPoliciesAbstained": True}


def run(checkpoint, weights, release):
    with TemporaryDirectory(prefix="rtm-execution-types-") as folder:
        root = Path(folder)
        provider_path, ledger = root / "provider.db", root / "ledger.db"
        restored_ledger = root / "restored.db"
        provider_db(provider_path)
        manifest = root / "scopes.json"
        manifest.write_text(json.dumps({"scopes": [{"name": scope, "schema": SCHEMA.document,
            "points": [{"payload": {"sample": i}, "context": {}} for i in range(len(FAULTS))],
            "compound": False, "bind_policy_version": True, "require_execution_receipts": True,
            "failure_codes": ["syntax", "limit"]} for scope in SCOPES]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(arg for name in SCOPES for arg in ("--versioned-execution-scope", name)))
        with providers(provider_path) as tools, serve(root, options, ledger, viewer, executor, startup_timeout=180) as (
                process, reader, writer):
            saved = {}
            for scope in SCOPES:
                assert observed(writer, scope, 1) == {"revision": 0, "status": "abstained"}
                saved[scope] = seed(tools, provider_path, reader, writer, scope)
            process.kill()
            assert process.wait(timeout=20) < 0
        Ledger(ledger).backup(restored_ledger)
        with providers(provider_path) as tools, serve(root, options, restored_ledger, viewer, executor, startup_timeout=180) as (
                _, _, writer):
            reports = {scope: restart(tools, provider_path, writer, scope, *saved[scope]) for scope in SCOPES}
        with closing(sqlite3.connect(provider_path)) as db:
            count = dict(db.execute("SELECT scope,count(*) FROM executions GROUP BY scope"))
        assert count == dict.fromkeys(SCOPES, 6), count
        audits = {}
        for path, revision in ((ledger, 7), (restored_ledger, 9)):
            audited = subprocess.run((sys.executable, "-m", "rtm_service", "audit-schema", "--db", str(path), *common),
                                     capture_output=True, text=True, check=True, timeout=180)
            audits[path.stem] = json.loads(audited.stdout)
            assert audits[path.stem] == dict.fromkeys(SCOPES, revision), audits[path.stem]
    return {"run": 510, "releaseCommit": release, "scopes": reports, "physicalExecutions": count, "journalAudits": audits,
            "checkpointRevision": REVISION, "checkpointFilesSha256": FILES, "memoryWeightsSha256": digest(weights)}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(execute, Path(sys.argv[2])), name="Native validation", structured=True, payload_model=ProviderCall)
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--checkpoint", type=Path, required=True)
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--release-commit", required=True)
        args = parser.parse_args()
        print(json.dumps(run(args.checkpoint, args.weights, args.release_commit), indent=2, sort_keys=True))
