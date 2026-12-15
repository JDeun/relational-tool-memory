"""Exercise failure-type-only content changes through the deployed schema service."""

import argparse
import json
import secrets
import sqlite3
import subprocess
import sys
from contextlib import closing, contextmanager
from functools import partial
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from qwen35_checkpoint import FILES, REVISION
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_schema_release import API, append, event, serve
from rtm_schema_typed_execution import (
    ROUTE,
    SCHEMA,
    VERSION,
    ProviderCall,
    actual,
    defects,
    execute,
    execution_event,
    observed,
    provider_db,
    query,
    token,
)
from rtm_schema_typed_execution import SCOPES as TRANSPORTS
from rtm_typed_failure_training import digest

from rtm_service.ledger import Ledger

RUN = 513
FAULTS = (0, 0, 0, 0, 1, 1, 1, 1, 1, 1)
WITNESSES = (4, 6)
ACTIVITY = (0, 1, 2, 5, 7)
INITIAL = (0, 3, 4, 6, 8)
CASES = ("persistent", "transient", "mixed", "stable")
SCOPES = {f"{mode}-{case}-{kind}": TRANSPORTS[kind]
          for mode, case, kind in product(("binary", "typed"), CASES, TRANSPORTS)}


class TemporalCall(ProviderCall):
    scope: str


PROVIDER_API = {"openapi": "3.1.0", "info": {"title": "Versioned content validation", "version": "1"},
                "paths": {ROUTE: {"post": {"requestBody": {"content": {
                    "application/json": {"schema": TemporalCall.model_json_schema()}}}}}}}


@contextmanager
def providers(path):
    with (http_tool(partial(execute, path, scopes=SCOPES), published=PROVIDER_API, endpoint=ROUTE, structured=True) as http,
          mcp_tool(__file__, arguments=(str(path),), structured=True) as mcp):
        yield {"http": http, "mcp": mcp}


def mode(scope):
    first, scenario, _ = scope.split("-", 2)
    return first == "typed", scenario


def temporal(writer, scope):
    status, result = writer.request("GET", f"{API}/{scope}/temporal-plan")
    assert status == 200, (status, result)
    return result


def binary(writer, scope, point, purpose):
    status, result = writer.request("POST", f"{API}/{scope}/versioned-forecast", {
        "policy_version": VERSION, "attempt": token(scope, purpose), "forecast": query(point)})
    assert status == 200, (status, result)
    return result


def submit(writer, tools, scope, point, purpose, records, *, expected_kind=None):
    current = temporal(writer, scope)
    receipt = actual(tools, scope, point, purpose, scopes=SCOPES)
    if expected_kind is None:
        assert current["plan"] is None, (scope, purpose, current)
        submitted = execution_event(receipt, current["revision"], "observe", point=point)
    else:
        plan = current["plan"]
        assert plan is not None and (plan["kind"], plan["point"]) == (expected_kind, point), (scope, purpose, current)
        submitted = execution_event(receipt, current["revision"], "temporal_result", point=point,
                                    plan_sha256=plan["plan_sha256"])
    result = append(writer, scope, submitted)
    assert result == {"revision": current["revision"] + 1, "replayed": False}
    records.append({"purpose": purpose, "event": submitted})
    return submitted


def replace_documents(path, scope, points, *, defects_code):
    for point in points:
        defects(path, scope, point, defects_code)


def prepare(writer, tools, path, scope):
    enabled, scenario = mode(scope)
    investigating = enabled and scenario != "stable"
    records = []
    append(writer, scope, event(SCHEMA, "registered-policy", 0, "policy_epoch", policy_version=VERSION))
    for point in INITIAL:
        submit(writer, tools, scope, point, f"baseline-{point}", records)
    assert observed(writer, scope, 8)["failure_code"] == "syntax"
    if scenario != "stable":
        replace_documents(path, scope, range(4, len(FAULTS)), defects_code=2)
    for index, point in enumerate(WITNESSES):
        submit(writer, tools, scope, point, f"detected-{index}", records)
        if investigating:
            assert observed(writer, scope, 8)["status"] == "abstained"
            assert binary(writer, scope, 9, f"pending-{index}")["status"] == "abstained"
        submit(writer, tools, scope, point, f"rechecked-{index}", records,
               expected_kind="recheck" if investigating else None)
    for point in ACTIVITY:
        submit(writer, tools, scope, point, f"activity-{point}", records)
    state = temporal(writer, scope)
    expected = "late" if investigating else "active"
    assert state["phase"] == expected and state["epoch"] == 1, (scope, state)
    return {"records": records, "beforeKill": state, "beforeLateType": observed(writer, scope, 8)}


def correction(writer, tools, path, scope, target, records):
    replace_documents(path, scope, (WITNESSES[0],), defects_code=1)
    incorrect = actual(tools, scope, WITNESSES[0], "rectify-type", lookup=True, scopes=SCOPES)
    revision = temporal(writer, scope)["revision"]
    assert incorrect["outcome"] == 1 and incorrect["failure_code"] == "syntax"
    invalidating = execution_event(incorrect, revision, "correct", target=target)
    append(writer, scope, invalidating)
    records.append({"purpose": "rectify-type", "event": invalidating})
    invalidated = temporal(writer, scope)
    assert invalidated["phase"] == "invalidated" and invalidated["epoch"] == 2
    assert observed(writer, scope, WITNESSES[0])["status"] == "abstained"
    assert binary(writer, scope, 9, "invalidated")["status"] == "abstained"
    replace_documents(path, scope, (WITNESSES[0],), defects_code=2)
    verified = actual(tools, scope, WITNESSES[0], "restore-type", lookup=True, scopes=SCOPES)
    restoring = execution_event(verified, invalidated["revision"], "correct", target=target)
    append(writer, scope, restoring)
    records.append({"purpose": "restore-type", "event": restoring})
    assert temporal(writer, scope)["phase"] == "active" and observed(writer, scope, WITNESSES[0])["failure_code"] == "limit"
    return invalidated


def finish(writer, tools, path, scope, report):
    enabled, scenario = mode(scope)
    investigating = enabled and scenario != "stable"
    assert temporal(writer, scope) == report["beforeKill"]
    assert observed(writer, scope, 8) == report["beforeLateType"]
    if scenario == "transient":
        replace_documents(path, scope, range(4, len(FAULTS)), defects_code=1)
    if scenario == "mixed":
        replace_documents(path, scope, (WITNESSES[0],), defects_code=1)
    records = report["records"]
    late = [submit(writer, tools, scope, point, f"confirmed-{index}", records,
                   expected_kind="confirm" if investigating else None) for index, point in enumerate(WITNESSES)]
    state = temporal(writer, scope)
    assert state["plan"] is None, (scope, state)
    first = observed(writer, scope, WITNESSES[0])
    second = observed(writer, scope, WITNESSES[1])
    held = observed(writer, scope, 8)
    binary_read = binary(writer, scope, 9, "after-late")
    withheld = actual(tools, scope, 8, "withheld-type", scopes=SCOPES)
    withheld_binary = actual(tools, scope, 9, "withheld-binary", scopes=SCOPES)
    invalidated = None
    if enabled and scenario == "persistent":
        assert state["epoch"] == 2 and state["phase"] == "active", (scope, state)
        assert first["failure_code"] == second["failure_code"] == "limit" and held["status"] == "abstained"
        assert withheld["failure_code"] == "limit" and binary_read["status"] == "predicted"
        assert int(binary_read["probability"] >= .5) == withheld_binary["outcome"] == 1
        invalidated = correction(writer, tools, path, scope, late[0]["event_id"], records)
        replayed = binary(writer, scope, 9, "after-proof-restored")
        assert binary_read["probability"] == replayed["probability"]
    elif enabled and scenario == "mixed":
        assert state["epoch"] == 1 and state["phase"] == "unresolved"
        assert all(result["status"] == "abstained" for result in (first, second, held, binary_read))
    elif enabled:
        assert state["epoch"] == 1 and state["phase"] == "active"
        assert all(result["failure_code"] == "syntax" for result in (first, second, held))
    else:
        assert state["phase"] == "active" and state["epoch"] == 1
        assert held["failure_code"] == "syntax"
        assert withheld["failure_code"] == ("syntax" if scenario in ("stable", "transient") else "limit")
        assert binary_read["status"] == "predicted" and int(binary_read["probability"] >= .5) == withheld_binary["outcome"]
    final = temporal(writer, scope)
    return {**report, "afterLate": state, "afterLateTypes": [first, second, held], "binaryForecast": binary_read,
            "withheldReceipts": [withheld, withheld_binary], "proofInvalidated": invalidated, "final": final}


def declaration(scope):
    enabled, _ = mode(scope)
    return {"name": scope, "schema": SCHEMA.document, "compound": False,
            "points": [{"payload": {"sample": point}, "context": {}} for point in range(len(FAULTS))],
            "bind_policy_version": True, "require_execution_receipts": True, "failure_codes": ["syntax", "limit"],
            "temporal_probe_points": list(WITNESSES), "track_failure_transitions": enabled}


def run(checkpoint, weights, release):
    with TemporaryDirectory(prefix="rtm-typed-temporal-") as folder:
        root = Path(folder)
        provider, original, restored = root / "provider.db", root / "ledger.db", root / "restored.db"
        provider_db(provider, scopes=SCOPES, faults=FAULTS)
        manifest = root / "scopes.json"
        manifest.write_text(json.dumps({"scopes": [declaration(scope) for scope in SCOPES]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(arg for scope in SCOPES for arg in ("--versioned-execution-scope", scope)))
        with providers(provider) as tools, serve(root, options, original, viewer, executor, startup_timeout=180) as (pid, _, writer):
            prepared = {scope: prepare(writer, tools, provider, scope) for scope in SCOPES}
            pid.kill()
            assert pid.wait(timeout=20) < 0
        Ledger(original).backup(restored)
        with providers(provider) as tools, serve(root, options, restored, viewer, executor, startup_timeout=180) as (_, _, writer):
            reports = {scope: finish(writer, tools, provider, scope, prepared[scope]) for scope in SCOPES}
        audits = {}
        for path, field in ((original, "beforeKill"), (restored, "final")):
            audited = subprocess.run((sys.executable, "-m", "rtm_service", "audit-schema", "--db", str(path), *common),
                                     capture_output=True, text=True, check=True, timeout=180)
            audits[path.stem] = json.loads(audited.stdout)
            assert audits[path.stem] == {scope: report[field]["revision"] for scope, report in reports.items()}
        with closing(sqlite3.connect(provider)) as db:
            counts = dict(db.execute("SELECT scope,count(*) FROM executions GROUP BY scope"))
        assert counts == {scope: len(report["records"]) + len(report["withheldReceipts"]) for scope, report in reports.items()}
    return {"run": RUN, "releaseCommit": release, "scopes": reports, "physicalExecutions": counts, "journalAudits": audits,
            "checkpointRevision": REVISION, "checkpointFilesSha256": FILES, "memoryWeightsSha256": digest(weights)}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(execute, Path(sys.argv[2]), scopes=SCOPES), name="Versioned content validation", structured=True,
              payload_model=TemporalCall)
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--checkpoint", type=Path, required=True)
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--release-commit", required=True)
        args = parser.parse_args()
        print(json.dumps(run(args.checkpoint, args.weights, args.release_commit), indent=2, sort_keys=True))
