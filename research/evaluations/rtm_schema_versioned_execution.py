"""Exercise the product wrapper against real version-conditional HTTP and MCP tools."""

import argparse
from concurrent.futures import ThreadPoolExecutor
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
from threading import Lock, Thread
from time import monotonic

from anyio.from_thread import start_blocking_portal
from jsonschema import Draft202012Validator
from mcp import Client as MCPClient, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import MCPServer
from werkzeug.serving import make_server
from werkzeug.wrappers import Request, Response

from rtm_model.tool_schema import ToolSchema
from rtm_service.ledger import safe_journal_mode
from rtm_service.shadow import (DISPATCH_COMPARISON, EXTERNAL_DISPATCH_COMPARISON, RECEIPT_DISPATCH_COMPARISON,
                                VERSIONED_COMPARISON, export, now_utc, stamp)
from rtm_service.versioned_execution import (
    execute_versioned, recover_versioned, request_identity, stage_signature_payload, valid_attempt, valid_version,
)
from rtm_field_attestation import COHORT_SCHEMA, admit
from rtm_field_attestation_fixture import digest, dump, encoding, signatures_for
from rtm_field_cohort import SCHEMA as REGISTER_SCHEMA
from rtm_field_readiness import evaluate
from rtm_field_readiness_fixture import POLICY
from rtm_schema_dual_instruments import (
    API, Batch, HELD_MCP_NAMES, HELD_OPEN_NAMES, HELD_PROFILES, OPENAPI, PATH, ScopeTrial, declaration, instrument, serve,
)
from rtm_schema_versioned_load import exercise_versioned_load
from test_rtm_service import Client
from tool_transports import QuietHandler


def initialize(path, profiles=HELD_PROFILES):
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE settings(kind INTEGER, profile TEXT, gate_a INTEGER, gate_b INTEGER)")
        db.executemany("INSERT INTO settings VALUES (0, ?, ?, ?)",
                       [(p, index % 2, index // 2) for index, p in enumerate(profiles)])
        db.execute("CREATE TABLE active(kind INTEGER PRIMARY KEY, profile TEXT, version INTEGER NOT NULL)")
        db.execute("INSERT INTO active VALUES (0, ?, 1)", (profiles[0],))
        db.execute("CREATE TABLE executions(attempt TEXT PRIMARY KEY, request TEXT NOT NULL, receipt TEXT NOT NULL)")
        db.commit()


def require_provider_wal_runtime(path):
    if safe_journal_mode(sqlite3.sqlite_version_info) != "WAL":
        raise RuntimeError("The provider WAL trial requires a patched SQLite runtime.")
    with closing(sqlite3.connect(path)) as db:
        if db.execute("PRAGMA synchronous").fetchone()[0] < 2:
            raise RuntimeError("The provider WAL trial requires FULL or EXTRA synchronization.")


@contextmanager
def provider_journal(path, use_wal):
    if not use_wal:
        with closing(sqlite3.connect(path)) as db:
            mode = db.execute("PRAGMA journal_mode").fetchone()[0]
        yield mode
        return
    require_provider_wal_runtime(path)
    with closing(sqlite3.connect(path)) as db:
        mode = db.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        if mode != "wal":
            raise RuntimeError("Could not enable the provider WAL journal.")
        db.execute("SELECT 1 FROM active").fetchall()
        require_provider_wal_runtime(path)
        yield mode


def select_profile(path, kind, profile):
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE active SET profile=?, version=version+1 WHERE kind=?", (profile, kind))
        db.commit()


def active_policy(db, kind, profile=None):
    row = db.execute("""SELECT active.version, settings.gate_a, settings.gate_b FROM active JOIN settings
                         ON settings.kind = active.kind AND settings.profile = coalesce(?, active.profile)
                         WHERE active.kind=?""", (profile, kind)).fetchone()
    generation, first, second = row
    return f"policy-{generation}", first, second


def snapshot(path, payload, channels, *, profile_routed=False):
    with closing(sqlite3.connect(path)) as db:
        version, first, second = active_policy(db, payload["kind"], payload["profile"] if profile_routed else None)
    return {"policy_version": version, "measurements": dict(zip(channels, (first, second), strict=True))}


def reject(db, payload, first, second, *, mcp, executed_steps=None, executed_transitions=None):
    capacity = 3
    channels = HELD_MCP_NAMES if mcp else HELD_OPEN_NAMES
    for channel, enabled in zip(channels, (first, second), strict=True):
        before = int(capacity == 1)
        if enabled:
            capacity = 4 - capacity
        if executed_steps is not None and (enabled or executed_transitions is not None):
            executed_steps.append(channel)
        if executed_transitions is not None:
            executed_transitions.append([channel, before, int(capacity == 1)])
    units = 1 + payload["bad"]
    if not mcp:
        return int(not Draft202012Validator({"type": "array", "maxItems": capacity}).is_valid([1] * units))
    db.execute("CREATE TEMP TABLE attempt(units INTEGER, cap INTEGER, CHECK(units <= cap))")
    try:
        db.execute("INSERT INTO attempt VALUES (?, ?)", (units, capacity))
    except sqlite3.IntegrityError:
        return 1
    return 0


def preview(path, payload, *, mcp, profile_routed=False):
    with closing(sqlite3.connect(path)) as db:
        _, first, second = active_policy(db, payload["kind"], payload["profile"] if profile_routed else None)
        return {"rejected": reject(db, payload, first, second, mcp=mcp)}


def mark_route_witness(payload, transitions, *, mcp):
    """Encode the active route in a native parser and record the report and proof."""
    from rtm_route_execution_witness import read_native_marker

    point = payload["batch"] - 1000
    route, mode = point % 4, point // 4 % 4
    reported = (route + 1) % 4 if mode == 1 else route
    marker = read_native_marker("csv" if mcp else "ini", 0 if mode == 3 else 1 << route)
    bits = (reported >> 1, reported & 1, int(mode != 2), int(bool(marker & (1 << reported))))
    for name, bit in zip(("route-high", "route-low", "diagnostic-current", "route-confirmed"), bits, strict=True):
        transitions.append([name, transitions[-1][2], bit])


SELECTIVE_HISTORY = ("earlier-a", "earlier-b", "recent-a", "recent-b")


def selective_fixture_bits(point):
    return tuple(point >> shift & 1 for shift in (2, 3, 4, 5)), (point // 4 + point % 2) % 2


def selective_witness(payload, extra, *, mcp):
    from rtm_current_route_control import native
    from rtm_signed_route_transfer import span

    point = payload["batch"] - 1000
    route = point % 4
    history, proof = selective_fixture_bits(point)
    names = ("route-high", "route-low", *SELECTIVE_HISTORY, "route-confirmed")
    family = 2 if mcp else 0
    first = [native(family, bit, point * 8 + offset)
             for offset, bit in enumerate((route >> 1, route & 1, *history, proof))]
    role = "positive-control" if first[-1] else "repeat-probe"
    diagnostic = native(family + first[-1], extra, point * 8 + len(first))
    return span([*zip(names, first, strict=True), (role, diagnostic)])


def conditional(path, payload, policy_version, attempt, *, mcp, evidence_scope=None, profile_routed=False, trace_steps=False,
                trace_transitions=False, stage_signer=None, plan_sha256=None, adaptive_stage=False):
    assert valid_version(policy_version) and valid_attempt(attempt)
    metadata = {} if evidence_scope is None else {
        "scope": evidence_scope, "request_sha256": request_identity({"batch": payload} if mcp else payload, {})}
    trace = {"trace_steps": True} if trace_steps else {}
    if trace_transitions:
        assert trace_steps
        trace["trace_transitions"] = True
    if stage_signer is not None:
        assert trace_transitions and valid_attempt(plan_sha256)
        trace["plan_sha256"] = plan_sha256
    if adaptive_stage:
        trace["adaptive_stage"] = adaptive_stage
    if trace_steps and payload["bad"]:
        raise ValueError("Only benign validation can be used as an executed-stage reading.")
    binding = json.dumps({"payload": payload, "policy_version": policy_version, **metadata, **trace}, sort_keys=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute("BEGIN IMMEDIATE")
        saved = db.execute("SELECT request, receipt FROM executions WHERE attempt=?", (attempt,)).fetchone()
        if saved is not None:
            return json.loads(saved[1]) if binding == saved[0] else {"status": "attempt_conflict"}
        version, first, second = active_policy(db, payload["kind"], payload["profile"] if profile_routed else None)
        if version != policy_version:
            return {"status": "policy_changed", "attempt": attempt, "policy_version": version}
        if adaptive_stage and payload["batch"] >= 2000:
            branch, point = divmod(payload["batch"] - 2000, 256)
            if branch != 0 and branch - 1 != point % 4:
                first ^= 1
        steps = [] if trace_steps else None
        transitions = [] if trace_transitions else None
        witness = adaptive_stage and 1000 <= payload["batch"] < 1128
        if witness and adaptive_stage == "selective":
            transitions = selective_witness(payload, first, mcp=mcp)
            outcome = 0
        else:
            outcome = reject(db, payload, first, second, mcp=mcp, executed_steps=steps, executed_transitions=transitions)
            if witness:
                mark_route_witness(payload, transitions, mcp=mcp)
        if witness:
            steps[:] = [transition[0] for transition in transitions]
        receipt = {"status": "completed", "attempt": attempt, "policy_version": version, "outcome": outcome, **metadata}
        if trace_steps:
            receipt = {"receipt": receipt, "executed_steps": steps}
        if trace_transitions:
            receipt["executed_transitions"] = transitions
        if stage_signer is not None:
            receipt["signature"] = stage_signer.sign(stage_signature_payload(receipt, plan_sha256)).hex()
        db.execute("INSERT INTO executions VALUES (?, ?, ?)", (attempt, binding, json.dumps(receipt)))
        db.commit()
    return receipt


def lookup_attempt(path, attempt):
    assert valid_attempt(attempt)
    with closing(sqlite3.connect(path)) as db:
        row = db.execute("SELECT receipt FROM executions WHERE attempt=?", (attempt,)).fetchone()
    return {"receipt": json.loads(row[0]) if row else None}


def stage_signer_for(key_path):
    if key_path is None:
        return None
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    return Ed25519PrivateKey.from_private_bytes(key_path.read_bytes())


@contextmanager
def openapi_provider(path, *, evidence_scope=None, profile_routed=False, stage_receipts=False, stage_transitions=False,
                     stage_signing_key=None, adaptive_stage=False):
    schema = ToolSchema.from_openapi(OPENAPI, PATH, "post")
    signer = stage_signer_for(stage_signing_key)

    @Request.application
    def endpoint(request):
        if request.path == "/openapi.json" and request.method == "GET":
            return Response(json.dumps(OPENAPI), content_type="application/json")
        if request.path == "/settings" and request.method == "GET":
            reading = instrument(path, int(request.args["kind"]), HELD_OPEN_NAMES.index(request.args["channel"]))
            return Response(json.dumps(reading), content_type="application/json")
        if request.path == "/attempt" and request.method == "POST":
            return Response(json.dumps(lookup_attempt(path, request.get_json()["attempt"])), content_type="application/json")
        allowed = (PATH, "/snapshot", "/conditional", "/conditional-stage") if stage_receipts else (PATH, "/snapshot", "/conditional")
        if request.method != "POST" or request.path not in allowed:
            return Response(status=404)
        body = request.get_json()
        payload = body["payload"] if request.path in ("/conditional", "/conditional-stage") else body
        if not schema.validator.is_valid(payload):
            return Response(status=422)
        if request.path == PATH:
            result = preview(path, payload, mcp=False, profile_routed=profile_routed)
        elif request.path == "/snapshot":
            result = snapshot(path, payload, HELD_OPEN_NAMES, profile_routed=profile_routed)
        else:
            diagnostic = request.path == "/conditional-stage"
            result = conditional(path, payload, body["policy_version"], body["attempt"],
                                 mcp=False, evidence_scope=evidence_scope, profile_routed=profile_routed,
                                 trace_steps=diagnostic, trace_transitions=stage_transitions and diagnostic,
                                 stage_signer=signer if diagnostic else None, plan_sha256=body.get("plan_sha256"),
                                 adaptive_stage=diagnostic and adaptive_stage)
        code = {"policy_changed": 412, "attempt_conflict": 409}.get(result.get("status"), 200)
        return Response(json.dumps(result), status=code, content_type="application/json")

    with make_server("127.0.0.1", 0, endpoint, request_handler=QuietHandler, threaded=True) as server:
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
            def check(query, version, attempt, endpoint="/conditional", *, plan_sha256=None):
                body = {"payload": query["payload"], "policy_version": version, "attempt": attempt}
                if plan_sha256 is not None:
                    body["plan_sha256"] = plan_sha256
                return request("POST", endpoint, body, accepted=(200, 409, 412))

            provider = (tool, lambda query: request("POST", "/snapshot", query["payload"]), check,
                        lambda attempt: request("POST", "/attempt", {"attempt": attempt})["receipt"])
            def check_stage(query, version, attempt, *, plan_sha256=None):
                return check(query, version, attempt, "/conditional-stage", plan_sha256=plan_sha256)

            yield (*provider, check_stage) if stage_receipts else provider
        finally:
            server.shutdown()
            worker.join()


def serve_mcp_provider(path, *, evidence_scope=None, profile_routed=False, stage_receipts=False, stage_transitions=False,
                       stage_signing_key=None, adaptive_stage=False):
    server = MCPServer("Version-bound SQLite preview")
    signer = stage_signer_for(stage_signing_key)

    @server.tool()
    def check(batch: Batch) -> dict[str, int]:
        return preview(path, batch.model_dump(), mcp=True, profile_routed=profile_routed)

    @server.tool()
    def measure(kind: int, channel: str) -> dict[str, int]:
        return instrument(path, kind, HELD_MCP_NAMES.index(channel))

    @server.tool()
    def read_policy(batch: Batch) -> dict[str, object]:
        return snapshot(path, batch.model_dump(), HELD_MCP_NAMES, profile_routed=profile_routed)

    @server.tool()
    def conditional_check(batch: Batch, policy_version: str, attempt: str) -> dict[str, object]:
        return conditional(path, batch.model_dump(), policy_version, attempt, mcp=True, evidence_scope=evidence_scope,
                           profile_routed=profile_routed)

    @server.tool()
    def read_attempt(attempt: str) -> dict[str, object]:
        return lookup_attempt(path, attempt)

    if stage_receipts:
        @server.tool()
        def conditional_stages(batch: Batch, policy_version: str, attempt: str, plan_sha256: str | None = None) -> dict[str, object]:
            return conditional(path, batch.model_dump(), policy_version, attempt, mcp=True, evidence_scope=evidence_scope,
                               profile_routed=profile_routed, trace_steps=True, trace_transitions=stage_transitions,
                               stage_signer=signer, plan_sha256=plan_sha256, adaptive_stage=adaptive_stage)

    server.run(transport="stdio")


@contextmanager
def mcp_provider(path, *, provider_wal=False, evidence_scope=None, profile_routed=False, stage_receipts=False,
                 stage_transitions=False, stage_signing_key=None, adaptive_stage=False):
    arguments = [__file__, "--stdio", str(path)]
    env = {"PYTHONPATH": os.environ["PYTHONPATH"], "PYTHONDONTWRITEBYTECODE": "1"}
    if provider_wal:
        arguments.append("--provider-wal")
        if "LD_LIBRARY_PATH" in os.environ:
            env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
    if evidence_scope is not None:
        arguments.extend(("--evidence-scope", evidence_scope))
    if profile_routed:
        arguments.append("--profile-routed")
    if stage_receipts:
        arguments.append("--stage-receipts")
    if stage_transitions:
        arguments.append("--stage-transitions")
    if stage_signing_key is not None:
        arguments.extend(("--stage-signing-key", str(stage_signing_key)))
    if adaptive_stage == "selective":
        arguments.append("--selective-stage")
    elif adaptive_stage:
        arguments.append("--adaptive-stage")
    params = StdioServerParameters(command=sys.executable, args=arguments, env=env)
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
            def check(query, version, attempt, name="conditional_check", *, plan_sha256=None):
                arguments = {**query["payload"], "policy_version": version, "attempt": attempt}
                if plan_sha256 is not None:
                    arguments["plan_sha256"] = plan_sha256
                return call(name, arguments)

            provider = (tool, lambda query: call("read_policy", query["payload"]), check,
                        lambda attempt: call("read_attempt", {"attempt": attempt})["receipt"])
            def check_stage(query, version, attempt, *, plan_sha256=None):
                return check(query, version, attempt, "conditional_stages", plan_sha256=plan_sha256)

            yield (*provider, check_stage) if stage_receipts else provider


def count(path, attempt=None):
    with closing(sqlite3.connect(path)) as db:
        if attempt is None:
            return db.execute("SELECT count(*) FROM executions").fetchone()[0]
        return db.execute("SELECT count(*) FROM executions WHERE attempt=?", (attempt,)).fetchone()[0]


def attempt_id(*parts):
    return sha256(json.dumps(parts).encode()).hexdigest()


class VersionedCaptureTrial:
    def __init__(self, root, release_commit, scopes, *, dispatch=False, external_reference=None, comparison=None):
        self.root, self.trials = root, 0
        self._register_lock = Lock()
        self.dispatch_required = dispatch or external_reference is not None
        self.external_reference = external_reference
        self.recoveries = {}
        self.key = secrets.token_bytes(32)
        self.predictor, self.observer = secrets.token_hex(32), secrets.token_hex(32)
        if comparison is None:
            comparison = DISPATCH_COMPARISON if dispatch else VERSIONED_COMPARISON
            if self.external_reference is not None:
                comparison = EXTERNAL_DISPATCH_COMPARISON
        self.receipt_required = comparison == RECEIPT_DISPATCH_COMPARISON
        self.metadata = {"capture": secrets.token_hex(32), "reference_sha256": external_reference or "a"*64,
                         "release_commit": release_commit, "comparison": comparison, "source_kind": "fixture"}
        for name, data in (("capture-key", self.key), ("predictor", self.predictor.encode()), ("observer", self.observer.encode())):
            path = root / name
            path.write_bytes(data)
            path.chmod(0o600)
        self.config = root / "shadow.json"
        self.register = root / "upstream.jsonl"
        self.register.write_bytes(encoding(({"schema": REGISTER_SCHEMA, **self.metadata},)))
        self.config.write_bytes(dump({"capture": {**self.metadata, "scopes": list(scopes), "timeout_ms": 3000},
                                      "database": "shadow.sqlite3", "key_file": "capture-key",
                                      "prediction_token_file": "predictor", "outcome_token_file": "observer"}))

    def forecast(self, arm, envelope, *, verify_replay=True, reference_ppm=None):
        event = envelope["attempt"]
        with self._register_lock, self.register.open("ab") as stream:
            stream.write(encoding(({"scope": arm.name, "event": event, "eligible_at": stamp(now_utc())},)))
            stream.flush()
            os.fsync(stream.fileno())
            self.trials += 1
            first = self.trials == 1
        query = {"event": event, "forecast": envelope["forecast"], "policy_version": envelope["policy_version"]}
        if self.external_reference is not None:
            query.update(reference_sha256=self.external_reference, reference_ppm=reference_ppm,
                         reference_policy_version=envelope["policy_version"])
        path = f"{API}/{arm.name}/shadow-forecast"
        client = Client(arm.writes.port, self.predictor)
        if first:
            early = {"event": event, "status": "unverified", "outcome_at": stamp(now_utc())}
            observer = Client(arm.writes.port, self.observer)
            assert observer.request("POST", f"{API}/{arm.name}/shadow-outcome", early)[0] == 404
            if self.external_reference is not None:
                assert client.request("POST", path, {**query, "reference_sha256": "f"*64})[1]["error"] == "shadow_reference_changed"
                assert client.request("POST", path, {**query, "reference_policy_version": "other-policy"})[1]["error"] == "shadow_reference_version_conflict"
        status, receipt = client.request("POST", path, query)
        assert status == 200 and receipt["decision"]["attempt"] == event and not receipt["replayed"], (status, receipt)
        if verify_replay:
            assert client.request("POST", path, query) == (200, {**receipt, "replayed": True})
        if first and self.external_reference is not None:
            other_probability = 1 if reference_ppm == 0 else 0
            assert client.request("POST", path, {**query, "reference_ppm": other_probability})[1]["error"] == "shadow_event_conflict"
        return receipt["decision"]

    def dispatch(self, arm, version, attempt):
        if not self.dispatch_required:
            return
        args = {"event": attempt, "policy_version": version}
        path = f"{API}/{arm.name}/shadow-dispatch"
        if self.trials == 1:
            assert arm.reads.request("POST", path, args)[0] == 401
            assert Client(arm.writes.port, self.predictor).request("POST", path, args)[0] == 401
            premature = {**args, "status": "completed", "outcome": 0, "outcome_at": stamp(now_utc())}
            observer = Client(arm.writes.port, self.observer)
            assert observer.request("POST", f"{API}/{arm.name}/shadow-outcome", premature)[0] == (422 if self.receipt_required else 409)
            assert arm.writes.request("POST", path, {**args, "policy_version": "wrong-version"})[0] == 409
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(lambda _: arm.writes.request("POST", path, args), range(4)))
            assert results.count((201, {"granted": True})) == 1, results
            assert results.count((200, {"granted": False})) == 3, results
        else:
            assert arm.writes.request("POST", path, args) == (201, {"granted": True})

    def outcome(self, arm, result, *, verify_replay=True):
        outcome = {key: value for key, value in result.items() if key in ("status", "policy_version", "outcome")}
        if self.receipt_required and result["status"] == "completed":
            outcome["receipt"] = {key: value for key, value in result.items() if key != "forecast"}
        outcome.update(event=result["attempt"], outcome_at=stamp(now_utc()))
        client = Client(arm.writes.port, self.observer)
        path = f"{API}/{arm.name}/shadow-outcome"
        if self.trials == 1:
            assert client.request("POST", path, {**outcome, "policy_version": "incorrect-version"})[0] == 409
            status, response = client.request("POST", f"{API}/mcp/shadow-outcome", outcome)
            if self.receipt_required:
                assert status == 409 and response["error"] == "shadow_execution_receipt_conflict", response
            else:
                assert status == 404, response
        assert client.request("POST", path, outcome) == (201, {"replayed": False})
        if verify_replay:
            assert client.request("POST", path, outcome) == (200, {"replayed": True})

    def recover_after_restart(self, writes, *, physical_count=count):
        for name, (lookup, path, attempt, version, expected) in self.recoveries.items():
            assert writes.request("POST", f"{API}/{name}/shadow-dispatch",
                                  {"event": attempt, "policy_version": version}) == (200, {"granted": False})
            evidence = recover_versioned(attempt, version, lookup=lookup)
            assert evidence == expected and physical_count(path, attempt) == 1, evidence
            outcome = {"event": attempt, "outcome_at": stamp(now_utc()), "policy_version": version,
                       "status": "completed", "outcome": evidence["outcome"]}
            observer = Client(writes.port, self.observer)
            assert observer.request("POST", f"{API}/{name}/shadow-outcome", outcome) == (201, {"replayed": False})
            assert observer.request("POST", f"{API}/{name}/shadow-outcome", outcome) == (200, {"replayed": True})

    def report(self, policy=POLICY):
        path = self.root / "traces.jsonl"
        capture = dump(export(self.root / "shadow.sqlite3", path))
        trace = path.read_bytes()
        roster = self.register.read_bytes()
        policy_bytes = dump(policy)
        instant = datetime.now(timezone.utc)
        approval = {"schema": COHORT_SCHEMA, "capture_sha256": digest(capture), "cohort_sha256": digest(roster),
                    "policy_sha256": digest(policy_bytes), "approved_at": stamp(instant - timedelta(seconds=1)),
                    "expires_at": stamp(instant + timedelta(minutes=1))}
        deployment = {field: self.metadata[field] for field in ("capture", "comparison", "release_commit", "reference_sha256")}
        deployment["policy_sha256"] = digest(policy_bytes)
        signed = signatures_for(self.metadata["capture"], {"main": approval})
        verified = admit(BytesIO(trace), policy_bytes, capture, dump(approval), signed["envelopes"]["main"], deployment,
                         (signed["owner"], signed["reviewer"]), instant, cohort=BytesIO(roster), pseudonym_key=self.key)
        metrics = evaluate(BytesIO(trace), policy)
        assert verified["cohortVerified"] and verified["signedReviewVerified"] and not verified["passedAttestedFieldGate"]
        assert verified["enrolled"] == metrics["cases"] == self.trials, (verified, metrics)
        states = metrics["executionResponses"]
        assert states["completed"] == metrics["labeled"] >= 24
        assert states["policy_changed"] >= 12 and states.get("pending", 0) == 0
        assert states.get("unverified", 0) == (0 if self.dispatch_required else 2)
        utility = {}
        if "pairedUtility" in metrics:
            assert metrics["pairedUtility"] == verified["pairedUtility"]
            utility = {"pairedUtility": metrics["pairedUtility"], "policySha256": verified["policySha256"]}
        return {"executionResponses": states, "registered": verified["enrolled"], "labeled": metrics["labeled"],
                "rates": metrics["rates"], "pooledBrier": metrics["pooledBrier"], "signedVerified": True,
                "cohortVerified": True, "fieldEligible": verified["passedAttestedFieldGate"],
                **({"metricGates": metrics["gates"], "windowSeconds": metrics["windowSeconds"],
                    "p95Ms": metrics["p95Ms"], "p99Ms": metrics["p99Ms"]} if self.external_reference is not None else {}),
                **utility}


def exercise(arm, path, read, provider_execute, lookup, capture=None):
    initial_plan = arm.ticket("probe")

    def forecast(envelope):
        if capture is not None:
            return capture.forecast(arm, envelope)
        status, result = arm.request("POST", "versioned-forecast", envelope)
        assert status == 200, (status, result)
        return result

    def execute(query, version, attempt):
        if capture is not None:
            capture.dispatch(arm, version, attempt)
        return provider_execute(query, version, attempt)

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
    pending_recovery = capture is not None and capture.dispatch_required
    if capture is not None and not pending_recovery:
        capture.outcome(arm, {"attempt": attempt, "status": "unverified"})
    version, original = committed[0]
    select_profile(path, arm.kind, HELD_PROFILES[0])
    if pending_recovery:
        capture.recoveries[arm.name] = (lookup, path, attempt, version, original)
    else:
        assert provider_execute(request, version, attempt) == original and count(path, attempt) == 1
    assert count(path) == len(unknown) + 1
    auth = {"attempt": attempt, "policy_version": original["policy_version"], "forecast": arm.query(filled[0])}
    assert arm.request("POST", "versioned-forecast", auth, reader=True)[0] == 401
    assert arm.request("POST", "versioned-forecast", auth, alias="unapproved")[0] == 404
    assert arm.ticket("probe") == initial_plan
    return {"completed": len(unknown), "accurateLearnedFills": len(filled), "conflictsBeforeExecution": 6,
            "restoredPolicyConflicts": preserved_state, "ambiguousReplyReplayedExactlyOnce": True,
            "readerDenied": True, "unapprovedScopeDenied": True,
            "originalRevisionPreserved": arm.revision}


def release(checkpoint, weights, capture_release=None, *, dispatch=False, load_duration=None, window_seconds=None,
            provider_wal=False):
    with TemporaryDirectory(prefix="rtm-versioned-370-") as directory:
        root = Path(directory)
        http_db, mcp_db = root / "http.sqlite3", root / "mcp.sqlite3"
        initialize(http_db)
        initialize(mcp_db)
        with (provider_journal(http_db, provider_wal) as http_mode, provider_journal(mcp_db, provider_wal) as mcp_mode,
              openapi_provider(http_db) as http, mcp_provider(mcp_db, provider_wal=provider_wal) as mcp):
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
            capture = VersionedCaptureTrial(root, capture_release, providers, dispatch=dispatch) if capture_release else None
            if capture is not None:
                common = (*common, "--shadow-config", str(capture.config))
            database = root / "ledger.sqlite3"
            load = None
            with serve(root, common, database, *tokens, startup_timeout=150) as (process, reads, writes):
                reports, arms = {}, {}
                for name, (path, (tool, read, execute, lookup)) in providers.items():
                    arm = ScopeTrial(reads, writes, tool, cases[name], independent=True,
                                     prepare=lambda kind, profile: select_profile(path, kind, profile))
                    arm.run_plan()
                    reports[name] = exercise(arm, path, read, execute, lookup, capture)
                    arms[name] = arm
                assert sum(r["completed"] for r in reports.values()) >= 24
                if load_duration is not None:
                    load = exercise_versioned_load(arms, providers, capture, select_profile=select_profile, count=count,
                                                   duration=load_duration, window_seconds=window_seconds)
                if dispatch:
                    process.kill()
                    assert process.wait(timeout=20) < 0
            if dispatch:
                with serve(root, common, database, *tokens, startup_timeout=150) as (_, _, writes):
                    capture.recover_after_restart(writes)
            evidence = {"capture": capture.report()} if capture is not None else {}
            if dispatch:
                evidence["durability"] = {"singleGrantAcrossFourRequests": True, "recoveredAfterServiceKill": len(capture.recoveries),
                                           "providerOperationsRepeatedOnRecovery": 0}
        if capture is not None:
            with closing(sqlite3.connect(root / "shadow.sqlite3")) as db:
                evidence["storage"] = {"sqlite": sqlite3.sqlite_version,
                                       "shadowJournalMode": db.execute("PRAGMA journal_mode").fetchone()[0],
                                       "providerJournalModes": {"http": http_mode, "mcp": mcp_mode}}
            if load is not None:
                evidence["load"] = load
            return {"scopes": reports, "approvedCustomerCases": 0, **evidence}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        parser = argparse.ArgumentParser()
        parser.add_argument("path", type=Path)
        parser.add_argument("--provider-wal", action="store_true")
        parser.add_argument("--evidence-scope")
        parser.add_argument("--profile-routed", action="store_true")
        parser.add_argument("--stage-receipts", action="store_true")
        parser.add_argument("--stage-transitions", action="store_true")
        parser.add_argument("--stage-signing-key", type=Path)
        stage_mode = parser.add_mutually_exclusive_group()
        stage_mode.add_argument("--adaptive-stage", action="store_true")
        stage_mode.add_argument("--selective-stage", action="store_true")
        args = parser.parse_args(sys.argv[2:])
        if args.provider_wal:
            require_provider_wal_runtime(args.path)
        serve_mcp_provider(args.path, evidence_scope=args.evidence_scope, profile_routed=args.profile_routed,
                           stage_receipts=args.stage_receipts, stage_transitions=args.stage_transitions,
                           stage_signing_key=args.stage_signing_key,
                           adaptive_stage="selective" if args.selective_stage else args.adaptive_stage)
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--checkpoint", type=Path, required=True)
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--versioned-shadow-release", help="Enable the R371 signed field capture with this release SHA")
        parser.add_argument("--dispatch-guard", action="store_true", help="Verify the R374 durable single-dispatch protocol")
        parser.add_argument("--load-seconds", type=float, help="Time the R375 versioned live pipeline under mixed load")
        parser.add_argument("--load-window-seconds", type=int, help="Score separate fixed windows for R376")
        parser.add_argument("--provider-wal", action="store_true", help="Use patched, fully synchronous WAL on the two tools")
        args = parser.parse_args()
        if args.dispatch_guard and not args.versioned_shadow_release:
            parser.error("The dispatch guard requires a signed capture release.")
        if args.load_seconds is not None and (not args.dispatch_guard or not 1 <= args.load_seconds <= 900):
            parser.error("The mixed load requires the dispatch guard and a duration from 1 to 900 seconds.")
        if args.load_window_seconds is not None and (not args.load_seconds or args.load_window_seconds < 1
                                                      or args.load_seconds % args.load_window_seconds != 0):
            parser.error("The load duration must divide into complete windows.")
        if args.provider_wal and not args.load_seconds:
            parser.error("Provider WAL is qualified with the mixed load.")
        started = monotonic()
        run = 374 if args.dispatch_guard else 371 if args.versioned_shadow_release else 370
        if args.load_seconds is not None:
            run = 375
        if args.load_window_seconds is not None:
            run = 376
        print(json.dumps({"run": run, **release(args.checkpoint, args.weights, args.versioned_shadow_release,
                                                dispatch=args.dispatch_guard, load_duration=args.load_seconds,
                                                window_seconds=args.load_window_seconds, provider_wal=args.provider_wal),
                          "seconds": monotonic() - started}, indent=2))
