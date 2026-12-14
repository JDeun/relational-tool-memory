"""Exercise the product wrapper against real version-conditional HTTP and MCP tools."""

import argparse
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import secrets
import sqlite3
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Thread
from time import monotonic

from anyio.from_thread import start_blocking_portal
from jsonschema import Draft202012Validator
from mcp import Client as MCPClient, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import MCPServer
from werkzeug.serving import make_server
from werkzeug.wrappers import Request, Response

from rtm_model.tool_schema import ToolSchema
from rtm_service.shadow import VERSIONED_COMPARISON, export, now_utc, stamp
from rtm_service.versioned_execution import execute_versioned, valid_attempt, valid_version
from rtm_field_attestation import COHORT_SCHEMA, admit
from rtm_field_attestation_fixture import digest, dump, encoding, signatures_for
from rtm_field_cohort import SCHEMA as REGISTER_SCHEMA
from rtm_field_readiness import evaluate
from rtm_field_readiness_fixture import POLICY
from rtm_schema_dual_instruments import (
    API, Batch, HELD_MCP_NAMES, HELD_OPEN_NAMES, HELD_PROFILES, OPENAPI, PATH, ScopeTrial, declaration, instrument, serve,
)
from test_rtm_service import Client
from tool_transports import QuietHandler


def initialize(path):
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE settings(kind INTEGER, profile TEXT, gate_a INTEGER, gate_b INTEGER)")
        db.executemany("INSERT INTO settings VALUES (0, ?, ?, ?)",
                       [(p, index % 2, index // 2) for index, p in enumerate(HELD_PROFILES)])
        db.execute("CREATE TABLE active(kind INTEGER PRIMARY KEY, profile TEXT, version INTEGER NOT NULL)")
        db.execute("INSERT INTO active VALUES (0, ?, 1)", (HELD_PROFILES[0],))
        db.execute("CREATE TABLE executions(attempt TEXT PRIMARY KEY, request TEXT NOT NULL, receipt TEXT NOT NULL)")
        db.commit()


def select_profile(path, kind, profile):
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE active SET profile=?, version=version+1 WHERE kind=?", (profile, kind))
        db.commit()


def active_policy(db, kind):
    row = db.execute("""SELECT active.version, settings.gate_a, settings.gate_b FROM active JOIN settings
                         ON settings.kind = active.kind AND settings.profile = active.profile WHERE active.kind=?""",
                     (kind,)).fetchone()
    generation, first, second = row
    return f"policy-{generation}", first, second


def snapshot(path, payload, channels):
    with closing(sqlite3.connect(path)) as db:
        version, first, second = active_policy(db, payload["kind"])
    return {"policy_version": version, "measurements": dict(zip(channels, (first, second), strict=True))}


def reject(db, payload, first, second, *, mcp):
    capacity = 1 if first ^ second else 3
    units = 1 + payload["bad"]
    if not mcp:
        return int(not Draft202012Validator({"type": "array", "maxItems": capacity}).is_valid([1] * units))
    db.execute("CREATE TEMP TABLE attempt(units INTEGER, cap INTEGER, CHECK(units <= cap))")
    try:
        db.execute("INSERT INTO attempt VALUES (?, ?)", (units, capacity))
    except sqlite3.IntegrityError:
        return 1
    return 0


def preview(path, payload, *, mcp):
    with closing(sqlite3.connect(path)) as db:
        _, first, second = active_policy(db, payload["kind"])
        return {"rejected": reject(db, payload, first, second, mcp=mcp)}


def conditional(path, payload, policy_version, attempt, *, mcp):
    assert valid_version(policy_version) and valid_attempt(attempt)
    binding = json.dumps({"payload": payload, "policy_version": policy_version}, sort_keys=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute("BEGIN IMMEDIATE")
        saved = db.execute("SELECT request, receipt FROM executions WHERE attempt=?", (attempt,)).fetchone()
        if saved is not None:
            return json.loads(saved[1]) if binding == saved[0] else {"status": "attempt_conflict"}
        version, first, second = active_policy(db, payload["kind"])
        if version != policy_version:
            return {"status": "policy_changed", "attempt": attempt, "policy_version": version}
        outcome = reject(db, payload, first, second, mcp=mcp)
        receipt = {"status": "completed", "attempt": attempt, "policy_version": version, "outcome": outcome}
        db.execute("INSERT INTO executions VALUES (?, ?, ?)", (attempt, binding, json.dumps(receipt)))
        db.commit()
    return receipt


@contextmanager
def openapi_provider(path):
    schema = ToolSchema.from_openapi(OPENAPI, PATH, "post")

    @Request.application
    def endpoint(request):
        if request.path == "/openapi.json" and request.method == "GET":
            return Response(json.dumps(OPENAPI), content_type="application/json")
        if request.path == "/settings" and request.method == "GET":
            reading = instrument(path, int(request.args["kind"]), HELD_OPEN_NAMES.index(request.args["channel"]))
            return Response(json.dumps(reading), content_type="application/json")
        if request.method != "POST" or request.path not in (PATH, "/snapshot", "/conditional"):
            return Response(status=404)
        body = request.get_json()
        payload = body["payload"] if request.path == "/conditional" else body
        if not schema.validator.is_valid(payload):
            return Response(status=422)
        if request.path == PATH:
            result = preview(path, payload, mcp=False)
        elif request.path == "/snapshot":
            result = snapshot(path, payload, HELD_OPEN_NAMES)
        else:
            result = conditional(path, payload, body["policy_version"], body["attempt"], mcp=False)
        code = {"policy_changed": 412, "attempt_conflict": 409}.get(result.get("status"), 200)
        return Response(json.dumps(result), status=code, content_type="application/json")

    with make_server("127.0.0.1", 0, endpoint, request_handler=QuietHandler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        client = Client(server.server_port, "")

        def request(method, route, payload=None, *, accepted=(200,)):
            status, result = client.request(method, route, payload, auth=False)
            assert status in accepted, (status, result)
            return result

        try:
            published = request("GET", "/openapi.json")
            tool = (ToolSchema.from_openapi(published, PATH, "post"), lambda payload: request("POST", PATH, payload)["rejected"],
                    lambda kind, name: request("GET", f"/settings?kind={kind}&channel={name}"), HELD_OPEN_NAMES, ())
            yield (tool, lambda query: request("POST", "/snapshot", query["payload"]),
                   lambda query, version, attempt: request("POST", "/conditional",
                                                           {"payload": query["payload"], "policy_version": version,
                                                            "attempt": attempt}, accepted=(200, 409, 412)))
        finally:
            server.shutdown()
            worker.join()


def serve_mcp_provider(path):
    server = MCPServer("Version-bound SQLite preview")

    @server.tool()
    def check(batch: Batch) -> dict[str, int]:
        return preview(path, batch.model_dump(), mcp=True)

    @server.tool()
    def measure(kind: int, channel: str) -> dict[str, int]:
        return instrument(path, kind, HELD_MCP_NAMES.index(channel))

    @server.tool()
    def read_policy(batch: Batch) -> dict[str, object]:
        return snapshot(path, batch.model_dump(), HELD_MCP_NAMES)

    @server.tool()
    def conditional_check(batch: Batch, policy_version: str, attempt: str) -> dict[str, object]:
        return conditional(path, batch.model_dump(), policy_version, attempt, mcp=True)

    server.run(transport="stdio")


@contextmanager
def mcp_provider(path):
    params = StdioServerParameters(command=sys.executable, args=[__file__, "--stdio", str(path)],
                                   env={"PYTHONPATH": os.environ["PYTHONPATH"], "PYTHONDONTWRITEBYTECODE": "1"})
    with TemporaryFile(mode="w+") as log, start_blocking_portal() as portal:
        client = MCPClient(stdio_client(params, errlog=log))
        with portal.wrap_async_context_manager(client):
            tools = {tool.name: tool for tool in portal.call(client.list_tools).tools}

            def call(name, arguments):
                result = portal.call(client.call_tool, name, arguments)
                assert not result.is_error, result
                return result.structured_content

            tool = (ToolSchema.from_mcp(tools["check"]), lambda payload: call("check", payload)["rejected"],
                    lambda kind, name: call("measure", {"kind": kind, "channel": name}), HELD_MCP_NAMES, ("batch",))
            yield (tool, lambda query: call("read_policy", query["payload"]),
                   lambda query, version, attempt: call("conditional_check",
                                                        {**query["payload"], "policy_version": version, "attempt": attempt}))


def count(path, attempt=None):
    with closing(sqlite3.connect(path)) as db:
        if attempt is None:
            return db.execute("SELECT count(*) FROM executions").fetchone()[0]
        return db.execute("SELECT count(*) FROM executions WHERE attempt=?", (attempt,)).fetchone()[0]


def attempt_id(*parts):
    return sha256(json.dumps(parts).encode()).hexdigest()


class VersionedCaptureTrial:
    def __init__(self, root, release_commit, scopes):
        self.root, self.trials = root, []
        self.key = secrets.token_bytes(32)
        self.predictor, self.observer = secrets.token_hex(32), secrets.token_hex(32)
        self.metadata = {"capture": secrets.token_hex(32), "reference_sha256": "a"*64,
                         "release_commit": release_commit, "comparison": VERSIONED_COMPARISON, "source_kind": "fixture"}
        for name, data in (("capture-key", self.key), ("predictor", self.predictor.encode()), ("observer", self.observer.encode())):
            path = root / name
            path.write_bytes(data)
            path.chmod(0o600)
        self.config = root / "shadow.json"
        self.config.write_bytes(dump({"capture": {**self.metadata, "scopes": list(scopes), "timeout_ms": 3000},
                                      "database": "shadow.sqlite3", "key_file": "capture-key",
                                      "prediction_token_file": "predictor", "outcome_token_file": "observer"}))

    def forecast(self, arm, envelope):
        event = envelope["attempt"]
        self.trials.append({"scope": arm.name, "event": event, "eligible_at": stamp(now_utc())})
        query = {"event": event, "forecast": envelope["forecast"], "policy_version": envelope["policy_version"]}
        path = f"{API}/{arm.name}/shadow-forecast"
        client = Client(arm.writes.port, self.predictor)
        if len(self.trials) == 1:
            early = {"event": event, "status": "unverified", "outcome_at": stamp(now_utc())}
            observer = Client(arm.writes.port, self.observer)
            assert observer.request("POST", f"{API}/{arm.name}/shadow-outcome", early)[0] == 404
        status, receipt = client.request("POST", path, query)
        assert status == 200 and receipt["decision"]["attempt"] == event and not receipt["replayed"], (status, receipt)
        assert client.request("POST", path, query) == (200, {**receipt, "replayed": True})
        return receipt["decision"]

    def outcome(self, arm, result):
        outcome = {key: value for key, value in result.items() if key in ("status", "policy_version", "outcome")}
        outcome.update(event=result["attempt"], outcome_at=stamp(now_utc()))
        client = Client(arm.writes.port, self.observer)
        path = f"{API}/{arm.name}/shadow-outcome"
        if len(self.trials) == 1:
            assert client.request("POST", path, {**outcome, "policy_version": "incorrect-version"})[0] == 409
            assert client.request("POST", f"{API}/mcp/shadow-outcome", outcome)[0] == 404
        assert client.request("POST", path, outcome) == (201, {"replayed": False})
        assert client.request("POST", path, outcome) == (200, {"replayed": True})

    def report(self):
        path = self.root / "traces.jsonl"
        capture = dump(export(self.root / "shadow.sqlite3", path))
        trace = path.read_bytes()
        roster = encoding(({"schema": REGISTER_SCHEMA, **self.metadata}, *self.trials))
        policy = dump(POLICY)
        instant = datetime.now(timezone.utc)
        approval = {"schema": COHORT_SCHEMA, "capture_sha256": digest(capture), "cohort_sha256": digest(roster),
                    "policy_sha256": digest(policy), "approved_at": stamp(instant - timedelta(seconds=1)),
                    "expires_at": stamp(instant + timedelta(minutes=1))}
        deployment = {field: self.metadata[field] for field in ("capture", "comparison", "release_commit", "reference_sha256")}
        deployment["policy_sha256"] = digest(policy)
        signed = signatures_for(self.metadata["capture"], {"main": approval})
        verified = admit(BytesIO(trace), policy, capture, dump(approval), signed["envelopes"]["main"], deployment,
                         (signed["owner"], signed["reviewer"]), instant, cohort=BytesIO(roster), pseudonym_key=self.key)
        metrics = evaluate(BytesIO(trace), POLICY)
        assert verified["cohortVerified"] and verified["signedReviewVerified"] and not verified["passedAttestedFieldGate"]
        assert verified["enrolled"] == metrics["cases"] == len(self.trials), (verified, metrics)
        states = metrics["executionResponses"]
        assert states["completed"] == metrics["labeled"] >= 24
        assert states["policy_changed"] >= 12 and states["unverified"] == 2 and states.get("pending", 0) == 0
        return {"executionResponses": states, "registered": verified["enrolled"], "labeled": metrics["labeled"],
                "rates": metrics["rates"], "pooledBrier": metrics["pooledBrier"], "signedVerified": True,
                "cohortVerified": True, "fieldEligible": verified["passedAttestedFieldGate"]}


def exercise(arm, path, read, execute, capture=None):
    initial_plan = arm.ticket("probe")

    def forecast(envelope):
        if capture is not None:
            return capture.forecast(arm, envelope)
        status, result = arm.request("POST", "versioned-forecast", envelope)
        assert status == 200, (status, result)
        return result

    unknown = list(sorted(set(range(len(arm.rows))) - arm.touched))
    filled = []
    for index in unknown:
        arm.activate_point(index)
        query = arm.query(index)
        baseline = arm.predict(index, route="forecast")
        del query["measurements"]
        attempt = attempt_id(arm.name, index, "stable")
        result = execute_versioned(query, attempt, snapshot=read, forecast=forecast, execute=execute)
        assert result["status"] == "completed", result
        if capture is not None:
            capture.outcome(arm, result)
        comparison = result["forecast"]
        if baseline["status"] == "predicted":
            assert (comparison["status"], comparison["probability"]) == ("predicted", baseline["probability"])
        else:
            assert comparison["status"] == "tentative"
            filled.append(index)
        assert int(comparison["probability"] >= .5) == result["outcome"], result
    assert len(filled) >= 6 and count(path) == len(unknown), (filled, len(unknown), count(path))

    preserved_state = 0
    for number, index in enumerate(filled[:6]):
        arm.activate_point(index)
        arguments = arm.query(index)
        del arguments["measurements"]
        attempt = attempt_id(arm.name, index, "conflict")

        def switch_after_forecast(envelope):
            result = forecast(envelope)
            assert result["status"] == "tentative"
            original = arm.rows[index]["profile"]
            # The second policy differs in exactly one XOR gate. In half the
            # cases restore the settings before attempting the conditional run.
            other = HELD_PROFILES[HELD_PROFILES.index(original) ^ 1]
            select_profile(path, arm.kind, other)
            if number % 2:
                select_profile(path, arm.kind, original)
            return result

        conflict = execute_versioned(arguments, attempt, snapshot=read, forecast=switch_after_forecast, execute=execute)
        assert conflict["status"] == "policy_changed" and "forecast" not in conflict and count(path, attempt) == 0
        if capture is not None:
            capture.outcome(arm, conflict)
        preserved_state += number % 2

    arm.activate_point(filled[0])
    request = arm.query(filled[0])
    del request["measurements"]
    attempt = attempt_id(arm.name, "lost-reply")
    committed = []

    def lose_reply(query, version, identifier):
        committed.append((version, execute(query, version, identifier)))
        raise TimeoutError("simulated lost reply after tool execution")

    try:
        execute_versioned(request, attempt, snapshot=read, forecast=forecast, execute=lose_reply)
    except TimeoutError:
        pass
    else:
        raise AssertionError("An ambiguous transport error was not propagated.")
    assert len(committed) == count(path, attempt) == 1
    if capture is not None:
        capture.outcome(arm, {"attempt": attempt, "status": "unverified"})
    version, original = committed[0]
    select_profile(path, arm.kind, HELD_PROFILES[0])
    assert execute(request, version, attempt) == original and count(path, attempt) == 1
    assert count(path) == len(unknown) + 1
    auth = {"attempt": attempt, "policy_version": original["policy_version"], "forecast": arm.query(filled[0])}
    assert arm.request("POST", "versioned-forecast", auth, reader=True)[0] == 401
    assert arm.request("POST", "versioned-forecast", auth, alias="unapproved")[0] == 404
    assert arm.ticket("probe") == initial_plan
    return {"completed": len(unknown), "accurateLearnedFills": len(filled), "conflictsBeforeExecution": 6,
            "restoredPolicyConflicts": preserved_state, "ambiguousReplyReplayedExactlyOnce": True,
            "readerDenied": True, "unapprovedScopeDenied": True,
            "originalRevisionPreserved": arm.revision}


def release(checkpoint, weights, capture_release=None):
    with TemporaryDirectory(prefix="rtm-versioned-370-") as directory:
        root = Path(directory)
        http_db, mcp_db = root / "http.sqlite3", root / "mcp.sqlite3"
        initialize(http_db)
        initialize(mcp_db)
        with openapi_provider(http_db) as http, mcp_provider(mcp_db) as mcp:
            providers = {"http": (http_db, http), "mcp": (mcp_db, mcp)}
            cases = {name: declaration(name, provider[0], 0, HELD_PROFILES, controlled=True)
                     for name, (_, provider) in providers.items()}
            ordinary = declaration("unapproved", http[0], 0, HELD_PROFILES, controlled=True)[0]
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()] + [ordinary]}))
            tokens = secrets.token_hex(32), secrets.token_hex(32)
            for name, value in zip(("viewer", "executor"), tokens, strict=True):
                key = root / name
                key.write_text(value)
                key.chmod(0o600)
            common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest),
                      "--versioned-execution-scope", "http", "--versioned-execution-scope", "mcp")
            capture = VersionedCaptureTrial(root, capture_release, providers) if capture_release else None
            if capture is not None:
                common = (*common, "--shadow-config", str(capture.config))
            with serve(root, common, root / "ledger.sqlite3", *tokens, startup_timeout=150) as (_, reads, writes):
                reports = {}
                for name, (path, (tool, read, execute)) in providers.items():
                    arm = ScopeTrial(reads, writes, tool, cases[name], independent=True,
                                     prepare=lambda kind, profile: select_profile(path, kind, profile))
                    arm.run_plan()
                    reports[name] = exercise(arm, path, read, execute, capture)
                assert sum(r["completed"] for r in reports.values()) >= 24
                evidence = {"capture": capture.report()} if capture is not None else {}
                return {"scopes": reports, "approvedCustomerCases": 0, **evidence}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        serve_mcp_provider(Path(sys.argv[2]))
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--checkpoint", type=Path, required=True)
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--versioned-shadow-release", help="Enable the R371 signed field capture with this release SHA")
        args = parser.parse_args()
        started = monotonic()
        run = 371 if args.versioned_shadow_release else 370
        print(json.dumps({"run": run, **release(args.checkpoint, args.weights, args.versioned_shadow_release),
                          "seconds": monotonic() - started}, indent=2))
