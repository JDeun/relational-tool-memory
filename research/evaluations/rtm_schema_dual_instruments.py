"""Exercise two automatically chosen instrument roles through the running service."""

import argparse
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
import secrets
import sqlite3
import sys
from subprocess import run
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Thread
from time import monotonic

from anyio.from_thread import start_blocking_portal
from jsonschema import Draft202012Validator
from mcp import Client as MCPClient, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel
from werkzeug.serving import make_server
from werkzeug.wrappers import Request, Response

from rtm_model.tool_schema import ToolSchema
from rtm_service.shadow import FALLBACK_COMPARISON, HYPOTHESIS_COMPARISON, export, stamp
from rtm_field_cohort import SCHEMA as COHORT_SCHEMA, reconcile
from rtm_field_readiness import evaluate, policy_from
from rtm_field_readiness_fixture import POLICY
from rtm_schema_release import API, append, event, serve
from rtm_unlogged_conditions import brier
from test_rtm_service import Client
from tool_transports import QuietHandler


MODES = ("exclusive", "conjunction", "single", "confounded")
PROFILES = tuple(f"zone-{i}" for i in range(4))
OPEN_NAMES = ("north", "south")
# Instrument names and their lexicographic order are different in the MCP schema.
MCP_NAMES = ("blue", "amber")
HELD_OPEN_NAMES = ("kappa", "echo")
HELD_MCP_NAMES = ("olive", "saffron")
HELD_PROFILES = ("équipe-est", "단지-서", "zona-norte", "区画-南")
MATCHED_WIDTH_PROFILES = ("côté", "단지-서", "zona", "区画-南")


class Batch(BaseModel):
    profile: str
    bad: int
    batch: int
    kind: int


PATH = "/check-batch"
OPENAPI = {"openapi": "3.1.2", "info": {"title": "Approval gate", "version": "1"},
           "paths": {PATH: {"post": {"requestBody": {"content": {"application/json": {
               "schema": Batch.model_json_schema()}}}, "responses": {"200": {"description": "Observed result"}}}}}}


def instrument(database, kind, axis):
    with closing(sqlite3.connect(database)) as db:
        readings = db.execute("SELECT profile, gate_a, gate_b FROM settings WHERE kind = ?", (kind,)).fetchall()
    return {profile: (first, second)[axis] for profile, first, second in readings}


def capacity(database, payload, controlled=False):
    with closing(sqlite3.connect(database)) as db:
        profile = payload["profile"]
        if controlled:
            (profile,) = db.execute("SELECT profile FROM active WHERE kind = ?", (payload["kind"],)).fetchone()
        first, second = db.execute("SELECT gate_a, gate_b FROM settings WHERE kind = ? AND profile = ?",
                                  (payload["kind"], profile)).fetchone()
    restricted = (first ^ second, first & second, first, first)[payload["kind"]]
    return 1 if restricted else 3


@contextmanager
def openapi_tool(database, held=False, controlled=False):
    schema = ToolSchema.from_openapi(OPENAPI, PATH, "post")
    names = HELD_OPEN_NAMES if held else OPEN_NAMES

    @Request.application
    def endpoint(request):
        if request.path == "/openapi.json" and request.method == "GET":
            value = OPENAPI
        elif request.path == "/settings" and request.method == "GET":
            value = instrument(database, int(request.args["kind"]), names.index(request.args["channel"]))
        elif request.path == PATH and request.method == "POST":
            payload = request.get_json()
            if not schema.validator.is_valid(payload):
                return Response(status=400)
            capacity_limit = capacity(database, payload, controlled)
            rule, items = ({"minItems": 4 - capacity_limit}, 3 - payload["bad"]) if held else (
                {"maxItems": capacity_limit}, 1 + payload["bad"])
            limit = Draft202012Validator({"type": "array", **rule})
            value = {"rejected": int(not limit.is_valid([1] * items))}
        else:
            return Response(status=404)
        return Response(json.dumps(value), content_type="application/json")

    with make_server("127.0.0.1", 0, endpoint, request_handler=QuietHandler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        client = Client(server.server_port, "")

        def request(method, path, payload=None):
            status, data = client.request(method, path, payload, auth=False)
            assert status == 200, (status, data)
            return data

        try:
            published = request("GET", "/openapi.json")
            yield (ToolSchema.from_openapi(published, PATH, "post"),
                   lambda payload: request("POST", PATH, payload)["rejected"],
                   lambda kind, name: request("GET", f"/settings?kind={kind}&channel={name}"),
                   names, ())
        finally:
            server.shutdown()
            worker.join()


def serve_mcp(database, held=False, controlled=False):
    server = MCPServer("SQL preview gate")
    names = HELD_MCP_NAMES if held else MCP_NAMES

    @server.tool()
    def preview(batch: Batch) -> dict[str, int]:
        limit = capacity(database, batch.model_dump(), controlled)
        with closing(sqlite3.connect(":memory:")) as db:
            check = "remaining >= 0" if held else "units <= cap"
            columns = "remaining INTEGER, cap INTEGER" if held else "units INTEGER, cap INTEGER"
            db.execute(f"CREATE TABLE plan({columns}, CHECK({check}))")
            units = limit - (1 + batch.bad) if held else 1 + batch.bad
            try:
                db.execute("INSERT INTO plan VALUES (?, ?)", (units, limit))
            except sqlite3.IntegrityError as error:
                assert check in str(error)
                return {"rejected": 1}
        return {"rejected": 0}

    @server.tool()
    def measure(kind: int, channel: str) -> dict[str, int]:
        return instrument(database, kind, names.index(channel))

    server.run(transport="stdio")


@contextmanager
def mcp_tool(database, held=False, controlled=False):
    mode = "--controlled-stdio" if controlled else "--held-stdio" if held else "--stdio"
    params = StdioServerParameters(command=sys.executable, args=[__file__, mode, str(database)],
                                   env={"PYTHONPATH": os.environ["PYTHONPATH"], "PYTHONDONTWRITEBYTECODE": "1"})
    with TemporaryFile(mode="w+") as log, start_blocking_portal() as portal:
        client = MCPClient(stdio_client(params, errlog=log))
        with portal.wrap_async_context_manager(client):
            published = {tool.name: tool for tool in portal.call(client.list_tools).tools}

            def call(tool, args):
                outcome = portal.call(client.call_tool, tool, args)
                assert not outcome.is_error, outcome
                return outcome.structured_content

            yield (ToolSchema.from_mcp(published["preview"]), lambda payload: call("preview", payload)["rejected"],
                   lambda kind, name: call("measure", {"kind": kind, "channel": name}),
                   HELD_MCP_NAMES if held else MCP_NAMES, ("batch",))


def declaration(name, transport, kind, profiles=PROFILES, *, controlled=False):
    schema, _, _, channels, nesting = transport
    rows = [{"profile": profile, "bad": bad, "batch": copy, "kind": kind}
            for profile, bad, copy in product(profiles, range(2), range(6))]
    arguments = ([{**row, "profile": ("고객", "équipe-opération")[row["batch"] % 2]} for row in rows]
                 if controlled else rows)
    payloads = [{"batch": row} for row in arguments] if nesting else arguments
    request = ["value", "request", *nesting]
    return {"name": name, "schema": schema.document, "compound": True,
            "points": [{"payload": p, "context": {}} for p in payloads],
            "instrumentation": {"purpose": "Confirm the current preview policy for a batch.",
                                "channels": {channel: f"Read registered setting {channel}." for channel in channels}},
            "relation_projection": {"capability": [*request, "kind"], "input": [*request, "bad"],
                                    "contexts": [["instrument", "*"], ["instrument", "*"]]},
            "hypothesis_prior": {"one-context": .25, "conjunction": .50, "exclusive": .25}}, rows, payloads


class ScopeTrial:
    def __init__(self, reads, writes, transport, case, *, independent, prepare=None):
        self.reads, self.writes = reads, writes
        self.schema, self.execute, self.read_instrument, self.channels, self.nesting = transport
        definition, self.rows, self.payloads = case
        self.name = definition["name"]
        self.kind = self.rows[0]["kind"]
        self.independent = independent
        self.prepare = prepare
        self.revision = 0
        self.measured = {}
        self.touched = set()
        self.probes = []
        self.actuals = {}

    def activate_point(self, index):
        if self.prepare is not None:
            profile = self.rows[index]["profile"]
            self.prepare(self.kind, profile)
            for channel, values in self.measured.items():
                assert self.read_instrument(self.kind, channel)[profile] == values[index]

    def execute_point(self, index):
        self.activate_point(index)
        outcome = self.execute(self.payloads[index])
        self.actuals[index] = outcome
        return outcome

    def same_request_witnesses(self):
        if not self.independent:
            return []
        interventions = {receipt["point"] for receipt in self.probes}
        active = self.touched & self.actuals.keys()
        roles = set()
        for first, second in product(active, repeat=2):
            if (first not in interventions or second in interventions or self.payloads[first] != self.payloads[second]
                    or self.actuals[first] == self.actuals[second]):
                continue
            changed = [name for name, values in self.measured.items() if values[first] != values[second]]
            if len(changed) == 1:
                roles.update(changed)
        return sorted(roles)

    def compare_tool_state_window(self, index, query, bound, expected, lock_settings):
        values = query["measurements"]
        different = next((i for i, payload in enumerate(self.payloads)
                          if self.payloads[index] == payload
                          and sum(channel[i] != values[name] for name, channel in self.measured.items()) == 1), None)
        assert different is not None
        self.activate_point(different)
        assert self.request("POST", "forecast", bound, reader=True) == (200, expected)
        changed = self.execute(self.payloads[index])
        self.activate_point(index)
        profile, competing = self.rows[index]["profile"], self.rows[different]["profile"]
        with lock_settings(self.kind, profile, competing):
            status, current = self.request("POST", "instrument-receipt", query)
            assert status == 200 and current["revision"] == self.revision
            protected = self.request("POST", "forecast", {**query, "instrument_receipt": current}, reader=True)
            assert protected == (200, expected), protected
            pinned = self.execute(self.payloads[index])
        prediction = int(expected["probability"] >= .5)
        return changed != pinned, changed != prediction, pinned == prediction

    def verify_instrument_receipts(self, predictions, lock_settings=None):
        fills, windows = [], []
        for index, prior in predictions.items():
            baseline = self.predict(index, route="forecast")
            if baseline["status"] != "abstained" or prior["status"] != "tentative":
                continue
            self.activate_point(index)
            query = self.query(index)
            assert self.request("POST", "instrument-receipt", query, reader=True)[0] == 401
            status, receipt = self.request("POST", "instrument-receipt", query)
            assert status == 200 and receipt["revision"] == self.revision
            bound = {**query, "instrument_receipt": receipt}
            expected = {field: prior[field] for field in ("status", "revision", "probability")}
            assert self.request("POST", "forecast", bound, reader=True) == (200, expected)
            wrong_state = {**bound, "measurements": bound["measurements"].copy()}
            wrong_state["measurements"][self.channels[0]] ^= 1
            assert self.request("POST", "forecast", wrong_state, reader=True)[1]["status"] in ("predicted", "abstained")
            outcome = self.execute_point(index)
            assert int(expected["probability"] >= .5) == outcome
            fills.append((index, bound, expected))
            if lock_settings is not None:
                windows.append(self.compare_tool_state_window(index, query, bound, expected, lock_settings))
        assert fills, self.name
        index, old, _ = fills[0]
        channel = self.channels[0]
        self.record("receipt-withdraw", "unmeasure", instrument=channel)
        del self.measured[channel]
        self.acquire()
        current = self.query(index)
        stale = self.request("POST", "forecast", old, reader=True)
        assert stale == (200, {"status": "abstained", "revision": self.revision}), stale
        status, receipt = self.request("POST", "instrument-receipt", current)
        assert status == 200 and receipt["revision"] == self.revision
        expected = {**fills[0][2], "revision": self.revision}
        assert self.request("POST", "forecast", {**current, "instrument_receipt": receipt}, reader=True) == (200, expected)
        return len(fills), current, receipt, expected, windows

    def request(self, method, route, body=None, *, reader=False, alias=None):
        client = self.reads if reader else self.writes
        return client.request(method, f"{API}/{alias or self.name}/{route}", body)

    def record(self, identity, kind, *, expect=201, **data):
        source = kind if self.independent else "shared-worker"
        receipt = event(self.schema, identity, self.revision, kind, **data)
        receipt["source"] = source
        response = self.request("POST", "events", receipt)
        assert response[0] == expect, response
        if expect == 201:
            self.revision = response[1]["revision"]
        return receipt

    def ticket(self, route):
        status, response = self.request("GET", route)
        assert status == 200 and response["revision"] == self.revision, (status, response)
        return response["plan"]

    def query(self, index):
        return {"payload": self.payloads[index], "context": {}, "schema_sha256": self.schema.digest,
                "measurements": {name: values[index] for name, values in self.measured.items()}}

    def predict(self, index, route="hypothesis-forecast"):
        status, response = self.request("POST", route, self.query(index), reader=(route == "forecast"))
        assert status == 200, (status, response)
        return response

    def acquire(self, *, verify_stale=False):
        while ticket := self.ticket("instrument-plan"):
            name = ticket["instrument"]
            readings = self.read_instrument(self.kind, name)
            values = [readings[row["profile"]] for row in self.rows]
            receipt = self.record(f"measure-{name}-{self.revision}", "measure",
                                   instrument=name, values=values, plan_sha256=ticket["plan_sha256"])
            if verify_stale:
                response = self.request("POST", "events", {**receipt, "event_id": "expired-measurement",
                                                          "expected_revision": self.revision})
                assert response[0] == 409, response
            self.measured[name] = values

    def observe(self, index):
        if index not in self.touched:
            self.record(f"observation-{index}", "observe", point=index, rejected=self.execute_point(index))
            self.touched.add(index)

    def run_plan(self, *, permit_unmeasured=False):
        assert self.predict(0)["status"] == "abstained"
        assert self.request("POST", "hypothesis-forecast", self.query(0), reader=True)[0] == 401
        contrasting = 42 if self.kind == 1 else 30
        for index in (0, 12, 24, 36, 6, contrasting):
            self.observe(index)
        self.acquire(verify_stale=True)
        if self.measured.keys() != set(self.channels):
            if permit_unmeasured:
                return
            raise AssertionError((self.name, sorted(self.measured), self.channels))
        assert self.predict(0)["status"] == "abstained"
        for round_number in range(10):
            ticket = self.ticket("probe")
            if ticket is None:
                return
            index = ticket["point"]
            assert index not in self.touched
            assert all(values[index] == values[ticket["anchor"]] for values in self.measured.values())
            outcome = self.execute_point(index)
            receipt = self.record(f"probe-{round_number}", "probe", point=index, rejected=outcome,
                                   plan_sha256=ticket["plan_sha256"])
            self.probes.append(receipt)
            self.touched.add(index)
            assert self.request("POST", "events", receipt) == (200, {"revision": self.revision, "replayed": True})
            stale = {**receipt, "event_id": "expired-probe", "expected_revision": self.revision}
            assert self.request("POST", "events", stale)[0] == 409
            for other, row in enumerate(self.rows):
                if (all(row[key] == self.rows[index][key] for key in row if key != "profile")
                        and sum(values[other] != values[index] for values in self.measured.values()) == 1):
                    self.observe(other)
            coverage = {(self.rows[i]["bad"], *(values[i] for values in self.measured.values())) for i in self.touched}
            if len(coverage) == 8 and self.predict(5)["status"] != "abstained":
                return

    def holdout(self, prospective=None, *, permit_abstention=False):
        unknown = sorted(set(range(len(self.rows))) - self.touched)
        forecasts = {i: self.predict(i) for i in unknown}
        structural = {i: self.predict(i, route="forecast") for i in unknown}
        if prospective is not None:
            outcomes = prospective.measure(self, unknown, forecasts, structural)
        if self.kind > 1 or not self.independent:
            assert all(value["status"] == "abstained" for value in forecasts.values()), forecasts
            return {"abstained": len(unknown), "interventions": len(self.probes)}, forecasts

        assert len(unknown) >= 12 and (permit_abstention or self.probes), (len(unknown), self.probes)
        if prospective is None:
            outcomes = [self.execute_point(i) for i in unknown]
        available = []
        for i, actual in zip(unknown, outcomes, strict=True):
            value = forecasts[i]
            if permit_abstention and value["status"] == "abstained":
                continue
            assert value["status"] == "tentative" and value["instruments"] == sorted(self.channels), value
            assert int(value["probability"] >= .5) == actual, (i, value, actual)
            available.append(i)
        if permit_abstention and not available:
            return {"held": len(unknown), "interventions": len(self.probes), "allLearnedAbstained": True,
                    "learned": brier([None] * len(unknown), outcomes),
                    "structural": brier([structural[i].get("probability") for i in unknown], outcomes)}, forecasts
        index = available[0]
        falsified = self.query(index)
        name = self.channels[0]
        if self.prepare is None:
            falsified["measurements"][name] ^= 1
        else:
            falsified["measurements"][name] = 2
        assert self.request("POST", "hypothesis-forecast", falsified)[1]["status"] == "abstained"
        alias = self.query(index)
        raw = (alias["payload"]["batch"] if self.nesting else alias["payload"]).copy()
        raw["profile"] = "zone-X"
        alias["payload"] = {"batch": raw} if self.nesting else raw
        assert self.request("POST", "hypothesis-forecast", alias)[1]["status"] == "abstained"
        del self.measured[name]
        self.record("withdraw-instrument", "unmeasure", instrument=name)
        assert self.predict(index)["status"] == "abstained"
        self.acquire()
        assert self.predict(index) == {**forecasts[index], "revision": self.revision}, self.name
        last = self.probes[-1]
        self.record("wrong-outcome", "correct", target=last["event_id"], rejected=1 - last["rejected"])
        assert any(self.predict(i).get("probability") != value["probability"] for i, value in forecasts.items())
        self.record("restore-outcome", "correct", target=last["event_id"], rejected=last["rejected"])
        restored = {i: self.predict(i) for i in unknown}
        assert all(restored[i] == {**forecasts[i], "revision": self.revision} for i in unknown)
        return {"held": len(unknown), "instruments": sorted(self.channels), "interventions": len(self.probes),
                "learned": brier([forecasts[i].get("probability") for i in unknown], outcomes),
                "structural": brier([structural[i].get("probability") for i in unknown], outcomes),
                "badReadingsAbstain": True, "unapprovedAliasesAbstain": True,
                "withdrawAndRestore": True}, restored


class ProspectiveTrial:
    def __init__(self, root, names, release_commit, comparison):
        self.root = root
        self.register, self.captured = [], []
        self.filled, self.preserved, self.comparison = 0, 0, comparison
        self.bad_fills = 0
        self.scope_regressions = {}
        self.key = secrets.token_bytes(32)
        self.tokens = {role: secrets.token_hex(32) for role in ("prediction", "outcome")}
        for name, secret in {"pair.key": self.key, **{role: token.encode() for role, token in self.tokens.items()}}.items():
            (root / name).write_bytes(secret)
            (root / name).chmod(0o600)
        self.binding = {"capture": sha256(self.key).hexdigest(), "reference_sha256": sha256(b"schema structural").hexdigest(),
                        "release_commit": release_commit, "source_kind": "fixture", "comparison": comparison}
        self.config = root / "shadow.json"
        self.config.write_text(json.dumps({"capture": {**self.binding, "scopes": list(names), "timeout_ms": 3000},
                                           "key_file": "pair.key", "database": "shadow.sqlite",
                                           "prediction_token_file": "prediction", "outcome_token_file": "outcome"}))

    def measure(self, arm, indices, candidates, references):
        base = f"{API}/{arm.name}"
        prediction = Client(arm.reads.port, self.tokens["prediction"])
        observation = Client(arm.reads.port, self.tokens["outcome"])
        outcomes = []
        difference = 0.0
        for index in indices:
            arm.activate_point(index)
            event_id = sha256(f"{arm.name}/{index}".encode()).hexdigest()
            attempt = {"event": event_id, "forecast": arm.query(index)}
            self.register.append({"scope": arm.name, "event": event_id,
                                  "eligible_at": stamp(datetime.now(timezone.utc))})
            if index == indices[0]:
                assert arm.reads.request("POST", f"{base}/shadow-forecast", attempt)[0] == 401
                assert observation.request("POST", f"{base}/shadow-forecast", attempt)[0] == 401
                injected = {**attempt, "reference_ppm": 0}
                assert prediction.request("POST", f"{base}/shadow-forecast", injected)[0] == 422
                early = {"event": event_id, "outcome": 0, "outcome_at": stamp(datetime.now(timezone.utc))}
                assert observation.request("POST", f"{base}/shadow-outcome", early)[0] == 404
            actual = prediction.request("POST", f"{base}/shadow-forecast", attempt)
            candidate, reference = candidates[index], references[index]
            if self.comparison == FALLBACK_COMPARISON and reference["status"] == "predicted":
                candidate = {**reference, "status": "structural"}
                self.preserved += 1
            expected = {"status": "abstained" if candidate["status"] == "abstained" else "predicted",
                        "probability": candidate.get("probability"), "reference_probability": reference.get("probability"),
                        "revision": arm.revision, "replayed": False,
                        "pair": {"candidate_status": candidate["status"], "reference_status": reference["status"],
                                 "revision": arm.revision}}
            assert actual == (200, expected), (actual, expected)
            outcomes.append(arm.execute_point(index))
            if self.comparison == FALLBACK_COMPARISON and reference["status"] == "abstained" and candidate["status"] != "abstained":
                self.filled += 1
                self.bad_fills += (arm.kind > 1 or not arm.independent or int(expected["probability"] >= .5) != outcomes[-1])
                difference += (expected["probability"] - outcomes[-1])**2 - .25
            outcome = {"event": event_id, "outcome": outcomes[-1], "outcome_at": stamp(datetime.now(timezone.utc))}
            if index == indices[0]:
                assert prediction.request("POST", f"{base}/shadow-outcome", outcome)[0] == 401
                changed = {"event": event_id, "forecast": arm.query(indices[1])}
                assert prediction.request("POST", f"{base}/shadow-forecast", changed)[0] == 409
            assert observation.request("POST", f"{base}/shadow-outcome", outcome) == (201, {"replayed": False})
            self.captured.append((base, attempt, {**expected, "replayed": True}))
        self.scope_regressions[arm.name] = difference / len(indices)
        return outcomes

    def verify(self, port):
        client = Client(port, self.tokens["prediction"])
        for base, attempt, expected in self.captured:
            assert client.request("POST", f"{base}/shadow-forecast", attempt) == (200, expected)

    def report(self):
        traces = self.root / "paired.jsonl"
        manifest = export(self.root / "shadow.sqlite", traces)
        roster = [json.dumps(item).encode() + b"\n" for item in ({"schema": COHORT_SCHEMA, **self.binding}, *self.register)]
        with traces.open("rb") as handle:
            joined = reconcile(BytesIO(b"".join(roster)), handle, json.dumps(manifest).encode(), self.key)
            handle.seek(0)
            report = evaluate(handle, policy_from(POLICY))
        assert joined["complete"] and joined["matched"] == len(self.register)
        assert report["labeled"] == len(self.register) and not report["eligiblePendingSourceVerification"]
        assert report["comparison"] == self.comparison
        gate = {}
        if self.comparison == FALLBACK_COMPARISON:
            checks = {"minimumFills": self.filled >= 12, "noWrongOrUnsupportedFills": self.bad_fills == 0,
                      "sameStructure": self.preserved == report["referenceResponses"].get("predicted", 0),
                      "pooledGain": report["pooledBrier"]["rtm"] < report["pooledBrier"]["reference"],
                      "noScopeRegression": all(delta <= 0 for delta in self.scope_regressions.values())}
            gate = {"learnedFills": self.filled, "structuralPreserved": self.preserved,
                    "wrongOrUnsupportedFills": self.bad_fills, "scopeBrierDelta": self.scope_regressions,
                    "gates": checks, "accepted": all(checks.values())}
        return {"registered": joined["enrolled"], "matched": joined["matched"], "labeled": report["labeled"],
                "learned": report["candidateResponses"], "structural": report["referenceResponses"],
                "pooledBrier": report["pooledBrier"], "p95Ms": report["p95Ms"], "p99Ms": report["p99Ms"],
                "directForecastMatch": True, "replayedAfterKill": True,
                "commercialEligible": report["eligiblePendingSourceVerification"], **gate}


def release(checkpoint, weights, prospective_commit=None, *, fallback=False, held=False, matched_width=False,
            controlled=False, receipt_pilot=False, state_window=False):
    with TemporaryDirectory(prefix="rtm-dual-361-") as temporary:
        root = Path(temporary)
        profiles = MATCHED_WIDTH_PROFILES if matched_width else HELD_PROFILES if held else PROFILES
        control_db = root / "policy.sqlite3"
        with closing(sqlite3.connect(control_db)) as db:
            db.execute("CREATE TABLE settings(kind INTEGER, profile TEXT, gate_a INTEGER, gate_b INTEGER)")
            db.executemany("INSERT INTO settings VALUES (?, ?, ?, ?)",
                           [(kind, profile, (i % 2 if held and kind < 2 else i // 2),
                             i // 2 if kind == 3 or (held and kind < 2) else i % 2)
                            for kind in range(len(MODES)) for i, profile in enumerate(profiles)])
            if controlled:
                db.execute("CREATE TABLE active(kind INTEGER PRIMARY KEY, profile TEXT NOT NULL)")
                db.executemany("INSERT INTO active VALUES (?, ?)", ((kind, profiles[0]) for kind in range(len(MODES))))
            db.commit()

        def prepare(kind, profile):
            with closing(sqlite3.connect(control_db)) as db:
                db.execute("UPDATE active SET profile = ? WHERE kind = ?", (profile, kind))
                db.commit()

        @contextmanager
        def lock_settings(kind, profile, competing):
            with closing(sqlite3.connect(control_db)) as reserved:
                reserved.execute("BEGIN IMMEDIATE")
                assert reserved.execute("SELECT profile FROM active WHERE kind = ?", (kind,)).fetchone() == (profile,)
                with closing(sqlite3.connect(control_db, timeout=.002)) as concurrent:
                    try:
                        concurrent.execute("UPDATE active SET profile = ? WHERE kind = ?", (competing, kind))
                    except sqlite3.OperationalError as error:
                        assert error.sqlite_errorcode == sqlite3.SQLITE_BUSY, error
                    else:
                        raise AssertionError("The competing writer changed a reserved tool state.")
                yield
                reserved.rollback()

        with openapi_tool(control_db, held, controlled) as http, mcp_tool(control_db, held, controlled) as mcp:
            cases = {f"{protocol}-{mode}": (tool, declaration(f"{protocol}-{mode}", tool, kind, profiles, controlled=controlled))
                     for protocol, tool in (("http", http), ("mcp", mcp)) for kind, mode in enumerate(MODES)}
            cases["same-source"] = (http, declaration("same-source", http, 0, profiles, controlled=controlled))
            manifest = root / "scopes.json"
            manifest.write_text(json.dumps({"scopes": [case[0] for _, case in cases.values()]}))
            viewer, executor = secrets.token_hex(32), secrets.token_hex(32)
            for name, value in (("viewer", viewer), ("executor", executor)):
                key = root / name
                key.write_text(value)
                key.chmod(0o600)
            database, backup = root / "active.sqlite3", root / "backup.sqlite3"
            common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
            comparison = FALLBACK_COMPARISON if fallback else HYPOTHESIS_COMPARISON
            prospective = ProspectiveTrial(root, cases, prospective_commit, comparison) if prospective_commit is not None else None
            live = (*common, "--shadow-config", str(prospective.config)) if prospective else common
            pilot_scopes = ("http-exclusive", "mcp-exclusive") if receipt_pilot else ()
            for name in pilot_scopes:
                live = (*live, "--hypothesis-fallback-scope", name)
            checked_receipts = {}
            saved, arms = {}, {}
            with serve(root, live, database, viewer, executor, startup_timeout=150) as (process, reads, writes):
                for name, (tool, case) in cases.items():
                    arm = ScopeTrial(reads, writes, tool, case, independent=name != "same-source",
                                     prepare=prepare if controlled else None)
                    arm.run_plan(permit_unmeasured=fallback and held)
                    report, predictions = arm.holdout(prospective, permit_abstention=fallback and held)
                    arms[name] = arm
                    saved[name] = (report, predictions)
                    if name in pilot_scopes:
                        checked_receipts[name] = arm.verify_instrument_receipts(predictions, lock_settings if state_window else None)
                        saved[name] = report, {i: {**result, "revision": arm.revision} for i, result in predictions.items()}
                assert arms["http-exclusive"].request("POST", "hypothesis-forecast", arms["http-exclusive"].query(6),
                                                      alias="mcp-exclusive")[0] == 409
                run([sys.executable, "-m", "rtm_service", "backup", "--db", str(database), "--output", str(backup)],
                    check=True, timeout=25, capture_output=True)
                process.kill()
                assert process.wait(timeout=20) < 0
            deltas = {}
            for mode in MODES[:2]:
                a, b = (saved[f"{protocol}-{mode}"][1] for protocol in ("http", "mcp"))
                shared = {index for index in a.keys() & b.keys() if "probability" in a[index] and "probability" in b[index]}
                assert all(a[index]["status"] == b[index]["status"] for index in a.keys() & b.keys())
                assert fallback and held or len(shared) >= 12
                deltas[mode] = max((abs(a[i]["probability"] - b[i]["probability"]) for i in shared), default=None)
                assert deltas[mode] is None or deltas[mode] <= .0001
            audits = {}
            for label, source in (("active", database), ("backup", backup)):
                command = [sys.executable, "-m", "rtm_service", "audit-schema", *common, "--db", str(source)]
                audits[label] = json.loads(run(command, check=True, capture_output=True, text=True, timeout=60).stdout)
                assert audits[label] == {name: arm.revision for name, arm in arms.items()}
                with serve(root, live if label == "active" else common, source, viewer, executor, startup_timeout=150) as (_, reads, writes):
                    if prospective and label == "active":
                        prospective.verify(writes.port)
                    if label == "active":
                        for name, (_, query, old, expected, _) in checked_receipts.items():
                            forecast = f"{API}/{name}/forecast"
                            assert reads.request("POST", forecast, {**query, "instrument_receipt": old}) == (
                                200, {"status": "abstained", "revision": expected["revision"]})
                            status, current = writes.request("POST", f"{API}/{name}/instrument-receipt", query)
                            assert status == 200
                            assert reads.request("POST", forecast, {**query, "instrument_receipt": current}) == (200, expected)
                    for name, (_, expected) in saved.items():
                        for index, value in expected.items():
                            assert writes.request("POST", f"{API}/{name}/hypothesis-forecast",
                                                  arms[name].query(index)) == (200, value)
            shadow_report = {"prospective": prospective.report()} if prospective else {}
    diagnostic = {"profileWidths": list(map(len, profiles))} if matched_width else {}
    if controlled:
        pairs = {name: arm.same_request_witnesses() for name, arm in arms.items()}
        diagnostic["actualSameRequestInterventionRoles"] = pairs
        witnesses = all(len(pairs[f"{protocol}-{mode}"]) == 2 for protocol in ("http", "mcp") for mode in MODES[:2])
        diagnostic["bothRolesInHeldPolicies"] = witnesses
        diagnostic["acceptedInterventionTrial"] = bool(prospective and witnesses and shadow_report["prospective"]["accepted"])
    if receipt_pilot:
        fills = {name: result[0] for name, result in checked_receipts.items()}
        diagnostic["verifiedReaderPilot"] = {"fills": fills, "oldRevisionRejected": True, "wrongStateRejected": True,
                                             "oldProcessRejected": True, "readerIssuanceRejected": True,
                                             "minimumFillsMet": sum(fills.values()) >= 12}
    if state_window:
        windows = [row for receipt in checked_receipts.values() for row in receipt[-1]]
        changed = sum(row[0] for row in windows)
        stale_wrong = sum(row[1] for row in windows)
        pinned_correct = sum(row[2] for row in windows)
        diagnostic["toolStateWindow"] = {"pairedRequests": len(windows), "externalChangesFlippingOutcome": changed,
                                         "incorrectAfterExternalChange": stale_wrong, "correctWithStatePinned": pinned_correct,
                                         "competingChangesRejectedWhilePinned": len(windows),
                                         "pinnedGatePassed": len(windows) >= 12 and pinned_correct == len(windows)}
    return {"scopes": {name: report for name, (report, _) in saved.items()}, "protocolDelta": deltas,
            "audit": audits, "killRecoveryExact": True, "backupRecoveryExact": True, "approvedCustomerCases": 0,
            **shadow_report, **diagnostic}


if __name__ == "__main__":
    if sys.argv[1:2] and sys.argv[1] in ("--stdio", "--held-stdio", "--controlled-stdio"):
        serve_mcp(Path(sys.argv[2]), sys.argv[1] != "--stdio", sys.argv[1] == "--controlled-stdio")
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--checkpoint", type=Path, required=True)
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--prospective-commit", help="Full release SHA for R362 paired shadow capture")
        parser.add_argument("--fallback", action="store_true", help="Use the R363 fallback routing policy")
        parser.add_argument("--held", action="store_true", help="Use the separate R363 functional holdout batch")
        parser.add_argument("--matched-profile-width", action="store_true", help="Use the R365 matched-width counterfactual")
        parser.add_argument("--fixed-payload-interventions", action="store_true", help="Use the R366 controlled-policy tools")
        parser.add_argument("--receipt-bound-pilot", action="store_true", help="Validate executor receipts in R367")
        parser.add_argument("--state-window-control", action="store_true", help="Validate expiry vs physical state changes in R369")
        args = parser.parse_args()
        if args.fallback and not args.prospective_commit or args.held and not args.fallback:
            parser.error("Fallback requires a release commit and the held batch requires fallback mode.")
        if args.matched_profile_width and not args.held:
            parser.error("Matched widths modify the held batch only.")
        if args.fixed_payload_interventions and (not args.held or args.matched_profile_width):
            parser.error("Fixed-payload interventions replace the held tool assignment.")
        if args.receipt_bound_pilot and not args.fixed_payload_interventions:
            parser.error("The receipt pilot uses the fixed-payload intervention tools.")
        if args.state_window_control and not args.receipt_bound_pilot:
            parser.error("The state window compares receipt-authorized tool predictions.")
        started = monotonic()
        run_number = 365 if args.matched_profile_width else 363 if args.fallback else 362 if args.prospective_commit else 361
        if args.fixed_payload_interventions:
            run_number = 366
        if args.receipt_bound_pilot:
            run_number = 367
        if args.state_window_control:
            run_number = 369
        print(json.dumps({"run": run_number, **release(args.checkpoint, args.weights, args.prospective_commit,
                                                       fallback=args.fallback, held=args.held,
                                                       matched_width=args.matched_profile_width,
                                                       controlled=args.fixed_payload_interventions,
                                                       receipt_pilot=args.receipt_bound_pilot,
                                                       state_window=args.state_window_control), "held": args.held,
                          "seconds": monotonic() - started}, indent=2))
