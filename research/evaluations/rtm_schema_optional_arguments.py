"""Test omitted and nullable arguments through actual tools and the durable service."""

import argparse
from contextlib import closing, contextmanager
from copy import deepcopy
from functools import partial
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import secrets
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from threading import RLock, Thread
from time import sleep
from types import SimpleNamespace

from anyio.from_thread import start_blocking_portal
import httpx
from jsonschema import Draft202012Validator
from mcp import Client as MCPClient, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, ConfigDict
from werkzeug.serving import make_server
from werkzeug.wrappers import Request, Response

from rtm_model.tool_schema import ToolSchema
from rtm_service.versioned_execution import execute_versioned, recover_versioned, valid_attempt, valid_version
from rtm_field_readiness import PAIRED_UTILITY, decode, policy_from
from rtm_schema_release import API, append, event, serve
from rtm_schema_versioned_execution import VersionedCaptureTrial
from tool_transports import QuietHandler


PATH = "/validate-ticket"
OPENAPI = {
    "openapi": "3.1.2",
    "info": {"title": "Ticket intake", "version": "1"},
    "paths": {PATH: {"post": {"requestBody": {"content": {"application/json": {
        "schema": {"$ref": "#/components/schemas/Ticket"}}}}, "responses": {"200": {"description": "Decision"}}}}},
    "components": {"schemas": {
        "Ticket": {"type": "object", "required": ["ticket"], "additionalProperties": False,
                   "properties": {"ticket": {"$ref": "#/components/schemas/Request"}}},
        "Request": {"type": "object", "required": ["size"], "additionalProperties": False,
                    "properties": {"size": {"type": "integer", "minimum": 0},
                                   "review": {"type": ["object", "null"], "additionalProperties": False}}},
    }},
}
CATALOG = {"purpose": "Determine the maximum accepted ticket size in the current processing plan.",
           "channels": {"capacity": "Read the enforced numeric capacity of the current processing plan.",
                        "display": "Read the character count of the decorative display label."}}
FREQUENCY_REFERENCE = sha256(b"rtm/optional-tool/initial-observation-capacity-frequency/laplace-1").hexdigest()
NEW_CAPACITIES = (3, 4, 6, 7, 8)


def request_payload(transport, amount, argument, *, numeric=False):
    envelope, metric, optional = (("ticket", "size", "review") if transport == "openapi"
                                  else ("parcel", "quantity", "approval"))
    payload = {metric: 0 if numeric else amount}
    if argument:
        payload[optional] = None if argument == 1 else amount if numeric else {}
    return {envelope: payload}


class IntakePolicy:
    def __init__(self, numeric=False):
        self.numeric = numeric
        self.lock = RLock()
        self.generation = 0
        self.executions = {}
        self.configure(5 if numeric else 3, False)

    def configure(self, capacity, paused):
        levels = range(2, 10) if self.numeric else (1, 3, 5)
        if capacity not in levels or type(paused) is not bool:
            raise ValueError("Unregistered fixture policy")
        with self.lock:
            self.capacity, self.paused = capacity, paused
            self.generation += 1
        return {"configured": True}

    def read_instrument(self, name):
        with self.lock:
            return {"value": {"capacity": self.capacity, "display": len("compact")}[name]}

    def snapshot(self):
        with self.lock:
            return {"policy_version": f"policy-{self.generation}",
                    "measurements": {name: self.read_instrument(name)["value"] for name in CATALOG["channels"]}}

    def conditional(self, payload, policy_version, attempt, execute):
        if not valid_version(policy_version) or not valid_attempt(attempt):
            raise ValueError("Invalid fixture execution binding")
        binding = json.dumps(payload, sort_keys=True), policy_version
        with self.lock:
            if attempt in self.executions:
                previous, receipt = self.executions[attempt]
                if previous != binding:
                    raise ValueError("Execution identifier was reused for a different request")
                return receipt.copy()
            current = f"policy-{self.generation}"
            if current != policy_version:
                return {"attempt": attempt, "policy_version": current, "status": "policy_changed"}
            receipt = {"attempt": attempt, "policy_version": current, "status": "completed", "outcome": execute(payload)}
            self.executions[attempt] = binding, receipt
            return receipt.copy()

    def receipt(self, attempt):
        with self.lock:
            execution = self.executions.get(attempt)
            return {"receipt": execution[1].copy() if execution else None}

    def operation_count(self):
        with self.lock:
            return {"completed": len(self.executions)}

    def ticket_rejected(self, payload):
        with closing(sqlite3.connect(":memory:")) as db:
            if self.numeric:
                db.execute("""CREATE TABLE ticket(size INTEGER, capacity INTEGER,
                            active INTEGER CHECK(active=1), review INTEGER NOT NULL DEFAULT 1,
                            CHECK(review <= capacity))""")
            else:
                db.execute("""CREATE TABLE ticket(size INTEGER, capacity INTEGER,
                            active INTEGER CHECK(active=1), review TEXT NOT NULL DEFAULT 'pending',
                            CHECK(size <= capacity))""")
            data = (payload["size"], self.capacity, int(not self.paused))
            try:
                if "review" in payload:
                    document = payload["review"]
                    review = json.dumps(document) if document is not None and not self.numeric else document
                    db.execute("INSERT INTO ticket VALUES (?, ?, ?, ?)", (*data, review))
                else:
                    db.execute("INSERT INTO ticket(size, capacity, active) VALUES (?, ?, ?)", data)
            except sqlite3.IntegrityError:
                return 1
        return 0

    def parcel_rejected(self, payload):
        contract = {"type": "object", "required": ["approval"],
                    "properties": {"approval" if self.numeric else "quantity": {"exclusiveMaximum": self.capacity}}}
        return int(not Draft202012Validator(False if self.paused else contract).is_valid(payload))


@contextmanager
def openapi(numeric=False):
    policy, path = IntakePolicy(numeric), ["ticket", "review"]
    document = deepcopy(OPENAPI)
    if numeric:
        document["components"]["schemas"]["Request"]["properties"]["review"] = {"type": ["integer", "null"]}
    plain = ToolSchema.from_openapi(document, PATH, "post")

    @Request.application
    def serve_ticket(request):
        if request.path == "/openapi.json" and request.method == "GET":
            value = document
        elif request.path == "/fixture-policy" and request.method == "POST":
            value = policy.configure(**request.get_json())
        elif request.path == "/measure" and request.method == "GET":
            value = policy.read_instrument(request.args["name"])
        elif request.path == "/snapshot" and request.method == "GET":
            value = policy.snapshot()
        elif request.path == "/receipt" and request.method == "GET":
            value = policy.receipt(request.args["attempt"])
        elif request.path == "/operation-count" and request.method == "GET":
            value = policy.operation_count()
        elif request.path == "/conditional" and request.method == "POST":
            body = request.get_json()
            payload = body["payload"]
            if not plain.validator.is_valid(payload):
                return Response(status=400)
            value = policy.conditional(payload["ticket"], body["policy_version"], body["attempt"], policy.ticket_rejected)
        elif request.path == PATH and request.method == "POST":
            payload = request.get_json()
            if not plain.validator.is_valid(payload):
                return Response(status=400)
            value = {"rejected": policy.ticket_rejected(payload["ticket"])}
        else:
            return Response(status=404)
        return Response(json.dumps(value), content_type="application/json")

    with make_server("127.0.0.1", 0, serve_ticket, request_handler=QuietHandler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False) as client:
                def call(method, route, **data):
                    response = client.request(method, route, **data)
                    response.raise_for_status()
                    return response.json()

                declaration = call("GET", "/openapi.json")
                yield (ToolSchema.from_openapi(declaration, PATH, "post", presence_paths=[path],
                                               optional_integer_paths=[path] if numeric else None),
                       ToolSchema.from_openapi(declaration, PATH, "post", presence_paths=[path] if numeric else None), path,
                       lambda cap, paused: call("POST", "/fixture-policy", json={"capacity": cap, "paused": paused}),
                       lambda channel: call("GET", "/measure", params={"name": channel})["value"],
                       lambda payload: call("POST", PATH, json=payload)["rejected"],
                       {"snapshot": lambda: call("GET", "/snapshot"),
                        "execute": lambda payload, version, attempt: call("POST", "/conditional",
                            json={"payload": payload, "policy_version": version, "attempt": attempt}),
                        "lookup": lambda attempt: call("GET", "/receipt", params={"attempt": attempt})["receipt"],
                        "count": lambda: call("GET", "/operation-count")["completed"]})
        finally:
            server.shutdown()
            worker.join()


class Approval(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Parcel(BaseModel):
    quantity: int
    approval: Approval | None = None


class NumericParcel(BaseModel):
    quantity: int
    approval: int | None = None


def serve_mcp(numeric=False):
    policy, server = IntakePolicy(numeric), MCPServer("Parcel intake preview")

    @server.tool()
    def configure(capacity: int, paused: bool) -> dict[str, bool]:
        return policy.configure(capacity, paused)

    @server.tool()
    def measure(name: str) -> dict[str, int]:
        return policy.read_instrument(name)

    parcel_schema = NumericParcel if numeric else Parcel

    @server.tool()
    def preview(parcel: parcel_schema) -> dict[str, int]:
        return {"rejected": policy.parcel_rejected(parcel.model_dump(exclude_unset=True))}

    @server.tool()
    def snapshot() -> dict[str, object]:
        return policy.snapshot()

    @server.tool()
    def execute(parcel: parcel_schema, policy_version: str, attempt: str) -> dict[str, object]:
        return policy.conditional(parcel.model_dump(exclude_unset=True), policy_version, attempt, policy.parcel_rejected)

    @server.tool()
    def receipt(attempt: str) -> dict[str, object]:
        return policy.receipt(attempt)

    @server.tool()
    def operation_count() -> dict[str, int]:
        return policy.operation_count()

    server.run(transport="stdio")


@contextmanager
def mcp(numeric=False):
    path = ["parcel", "approval"]
    params = StdioServerParameters(command=sys.executable,
                                   args=[str(Path(__file__).resolve()), "--numeric-stdio" if numeric else "--stdio"],
                                   env={"PYTHONPATH": os.environ["PYTHONPATH"], "PYTHONDONTWRITEBYTECODE": "1"})
    with TemporaryFile(mode="w+") as log, start_blocking_portal() as portal:
        client = MCPClient(stdio_client(params, errlog=log))
        with portal.wrap_async_context_manager(client):
            tool = next(item for item in portal.call(client.list_tools).tools if item.name == "preview")

            def call(name, arguments):
                response = portal.call(partial(client.call_tool, name, arguments=arguments))
                assert not response.is_error and isinstance(response.structured_content, dict), response
                return response.structured_content

            yield (ToolSchema.from_mcp(tool, presence_paths=[path], optional_integer_paths=[path] if numeric else None),
                   ToolSchema.from_mcp(tool, presence_paths=[path] if numeric else None), path,
                   lambda cap, paused: call("configure", {"capacity": cap, "paused": paused}),
                   lambda channel: call("measure", {"name": channel})["value"],
                   lambda payload: call("preview", payload)["rejected"],
                   {"snapshot": lambda: call("snapshot", {}),
                    "execute": lambda payload, version, attempt: call("execute",
                        {**payload, "policy_version": version, "attempt": attempt}),
                    "lookup": lambda attempt: call("receipt", {"attempt": attempt})["receipt"],
                    "count": lambda: call("operation_count", {})["completed"]})


def answer(reader, name, schema, payload, measurements):
    data = {"payload": payload, "context": {}, "schema_sha256": schema.digest, "measurements": measurements}
    route = f"{API}/{name}/forecast"
    status, response = reader.request("POST", route, data)
    assert status == 200, (status, response)
    return response, (route, data, response)


def observe_tool(tool, payload, row, *, paused=False):
    configure, _read, execute = tool[3:6]
    assert configure(row[1], paused) == {"configured": True}
    result = execute(payload)
    assert type(result) is int and result in (0, 1)
    return result


def measure(writer, name, schema, tool, grid, revision):
    configure, read, _execute = tool[3:6]
    acquired = {}
    while "capacity" not in acquired and len(acquired) < len(CATALOG["channels"]):
        status, result = writer.request("GET", f"{API}/{name}/instrument-plan")
        assert status == 200 and result["revision"] == revision and result["plan"], result
        plan = result["plan"]
        instrument = plan["instrument"]
        values = []
        for _, capacity, _ in grid:
            assert configure(capacity, False) == {"configured": True}
            values.append(read(instrument))
        revision = append(writer, name, event(schema, f"measure-{len(acquired)}", revision, "measure",
                          instrument=instrument, values=values, plan_sha256=plan["plan_sha256"]))["revision"]
        acquired[instrument] = values
    assert "capacity" in acquired
    return revision, acquired


def guarded_outcomes(reader, writer, name, control, schema, tool, held, payload_for, channels, revision,
                     *, capture=None, reference=None, interval=0):
    hooks = tool[6]
    path = f"{API}/{name}/versioned-forecast"
    arm = SimpleNamespace(name=name, writes=writer, reads=reader)

    def request(row):
        return {"payload": payload_for(row[0], row[2]), "context": {}, "schema_sha256": schema.digest}

    def snapshot(_query):
        state = hooks["snapshot"]()
        return {**state, "measurements": {channel: state["measurements"][channel] for channel in channels}}

    def run_attempt(row, identity, *, change=False, restore=False):
        if interval:
            sleep(interval)
        assert tool[3](row[1], False) == {"configured": True}
        attempt = sha256(f"{name}/{identity}".encode()).hexdigest()

        def forecast(envelope):
            if capture is None:
                status, reply = writer.request("POST", path, envelope)
                assert status == 200 and reply["revision"] == revision, (status, reply)
            else:
                ppm = reference(envelope["forecast"]["measurements"]["capacity"])
                reply = capture.forecast(arm, envelope, reference_ppm=ppm)
                assert reply["revision"] == revision
            if change:
                assert tool[3]({2: 5, 5: 9, 9: 2}[row[1]], False) == {"configured": True}
                if restore:
                    assert tool[3](row[1], False) == {"configured": True}
            return reply

        def execute(query, version, identifier):
            if capture is not None:
                capture.dispatch(arm, version, identifier)
            return hooks["execute"](query["payload"], version, identifier)

        versioned = execute_versioned(request(row), attempt, snapshot=snapshot, forecast=forecast, execute=execute)
        return versioned

    envelope = {"forecast": request(held[0]), "attempt": "a"*64, "policy_version": "policy-1"}
    assert reader.request("POST", path, envelope)[0] == 401
    assert writer.request("POST", f"{API}/{control}/versioned-forecast", envelope)[0] == 404
    before = hooks["count"]()
    completed = [run_attempt(row, f"held-{i}") for i, row in enumerate(held)]
    assert all(row["status"] == "completed" for row in completed)
    assert hooks["count"]() == before + len(completed)
    correct = sum(row["forecast"]["status"] == "predicted" and int(row["forecast"]["probability"] >= .5) == row["outcome"]
                  for row in completed)
    assert correct >= 12 and not any(row["forecast"]["status"] == "predicted"
                                    and int(row["forecast"]["probability"] >= .5) != row["outcome"] for row in completed)
    conflicts = [run_attempt(row, f"conflict-{i}", change=True, restore=i % 2 == 1) for i, row in enumerate(held[:6])]
    for conflict in conflicts:
        assert conflict["status"] == "policy_changed" and "forecast" not in conflict and hooks["lookup"](conflict["attempt"]) is None
    last = completed[-1]
    recovered = recover_versioned(last["attempt"], last["policy_version"], lookup=hooks["lookup"])
    assert recovered == {key: value for key, value in last.items() if key != "forecast"}
    assert hooks["count"]() == before + len(completed)
    if capture is not None:
        for result in (*completed[:-1], *conflicts):
            capture.outcome(arm, result)
        capture.recoveries[name] = (hooks["lookup"], hooks, last["attempt"], last["policy_version"], recovered)
    return [row["outcome"] for row in completed], {"matched": correct, "preExecutionConflicts": len(conflicts),
        "restoredPolicyConflicts": len(conflicts)//2, "readOnlyRecovery": True, "operations": hooks["count"]()-before,
        "readersAndUnapprovedScopesRejected": True}


def frequency_reference(observations, measured):
    by_capacity = {}
    for point, outcome in observations.items():
        by_capacity.setdefault(measured[point], []).append(outcome)
    pooled = tuple(observations.values())

    def probability(capacity):
        outcomes = by_capacity.get(capacity, pooled)
        return round(1_000_000 * (1 + sum(outcomes)) / (2 + len(outcomes)))

    return probability


def exercise(reader, writer, transport, tool, grid, held, *, numeric=False, guarded=False, capture=None, interval=0):
    schema, baseline = tool[:2]
    names = {f"{transport}-presence": schema, f"{transport}-control": baseline}
    candidate_name, control_name = names
    payload_for = partial(request_payload, transport, numeric=numeric)
    points = [payload_for(amount, state) for amount, _, state in grid]
    revisions = dict.fromkeys(names, 0)
    acquired = {}
    if numeric:
        seeds = [i for i, (amount, capacity, state) in enumerate(grid)
                 if capacity in (2, 9) and (state != 2 or amount in (0, 3, 6, 12))]
    else:
        seeds = [i for i, (amount, capacity, state) in enumerate(grid)
                 if amount in (0, 2, 4, 6) and capacity in (1, 5) and state != (2 if amount in (0, 6) else 1)]
    observations = {i: observe_tool(tool, points[i], grid[i]) for i in seeds}
    for name, declaration in names.items():
        for i, truth in observations.items():
            revisions[name] = append(writer, name, event(declaration, f"seed-{i}", revisions[name], "observe",
                                                         point=i, rejected=truth))["revision"]
        response, _ = answer(reader, name, declaration, points[seeds[0]], {})
        assert response["status"] == "abstained", response
        revisions[name], acquired[name] = measure(writer, name, declaration, tool, grid, revisions[name])

    interventions = 0
    while interventions < 12:
        status, reply = writer.request("GET", f"{API}/{candidate_name}/probe")
        assert status == 200 and reply["revision"] == revisions[candidate_name]
        plan = reply["plan"]
        if plan is None:
            break
        index = plan["point"]
        actual = observe_tool(tool, points[index], grid[index])
        identity = f"planned-{interventions}"
        revisions[candidate_name] = append(writer, candidate_name, event(schema, identity, revisions[candidate_name],
            "probe", point=index, rejected=actual, plan_sha256=plan["plan_sha256"]))["revision"]
        revisions[control_name] = append(writer, control_name, event(baseline, identity, revisions[control_name],
            "observe", point=index, rejected=actual))["revision"]
        interventions += 1
    assert interventions > 0

    forecasts = {name: [] for name in names}
    for row in held:
        payload = payload_for(row[0], row[2])
        assert tool[3](row[1], False) == {"configured": True}
        for name, declaration in names.items():
            inputs = {channel: tool[4](channel) for channel in acquired[name]}
            predicted, receipt = answer(reader, name, declaration, payload, inputs)
            assert predicted["revision"] == revisions[name]
            forecasts[name].append((predicted.get("probability"), receipt))
    policy_bound = None
    if guarded:
        reference = frequency_reference(observations, acquired[candidate_name]["capacity"]) if capture is not None else None
        actuals, policy_bound = guarded_outcomes(reader, writer, candidate_name, control_name, schema, tool, held,
                                                payload_for, acquired[candidate_name], revisions[candidate_name],
                                                capture=capture, reference=reference, interval=interval)
    else:
        actuals = [observe_tool(tool, payload_for(row[0], row[2]), row) for row in held]
    metrics = {}
    for name, entries in forecasts.items():
        pairs = [(p, truth) for (p, _), truth in zip(entries, actuals, strict=True)]
        metrics[name] = {"heldOut": len(pairs), "covered": sum(p is not None for p, _ in pairs),
                         "incorrect": sum(p is not None and int(p >= .5) != truth for p, truth in pairs),
                         "brier": sum(((.5 if p is None else p)-truth)**2 for p, truth in pairs) / len(pairs)}

    zero_and_omitted = None
    if numeric:
        zero_and_omitted = []
        for state in (2, 0):
            row = (0, 2, state)
            payload = payload_for(0, state)
            actual = observe_tool(tool, payload, row)
            measured = {channel: tool[4](channel) for channel in acquired[candidate_name]}
            predicted, _ = answer(reader, candidate_name, schema, payload, measured)
            assert predicted["status"] == "predicted" and int(predicted["probability"] >= .5) == actual
            zero_and_omitted.append(actual)
        assert zero_and_omitted == ([0, 0] if transport == "openapi" else [0, 1])
    first = next(i for i, actual in observations.items() if actual == 0)
    contradiction = observe_tool(tool, points[first], grid[first], paused=True)
    assert contradiction == 1
    route, query, prior = next(receipt for probability, receipt in forecasts[candidate_name] if probability is not None)
    revision = revisions[candidate_name]
    revision = append(writer, candidate_name, event(schema, "policy-conflict", revision, "observe",
                                                    point=first, rejected=contradiction))["revision"]
    assert reader.request("POST", route, query) == (200, {"status": "abstained", "revision": revision})
    revision = append(writer, candidate_name, event(schema, "conflict-withdrawn", revision, "retract",
                                                    target="policy-conflict"))["revision"]
    revisions[candidate_name] = revision
    assert reader.request("POST", route, query) == (200, {**prior, "revision": revision})

    replay = [(route, query, {**value, "revision": revisions[name]}) for name, entries in forecasts.items()
              for _, (route, query, value) in entries]
    return {"scopes": metrics, "instruments": {name: list(values) for name, values in acquired.items()},
            "initialObservations": len(seeds), "interventions": interventions,
            "withdrawalRestored": True, "revisions": revisions,
            **({"zeroAndOmitted": zero_and_omitted} if numeric else {}),
            **({"policyBound": policy_bound} if guarded else {})}, replay


def run(checkpoint, weights, *, numeric=False, guarded=False, external_release=None, field_window=False, field_policy=None):
    if numeric:
        rows = [(n, c, 2) for n, c in product(range(13), (2, 5, 9))]
        rows.extend((0, c, state) for c, state in product((2, 5, 9), (0, 1)))
        held = [row for row in rows if row[2] == 2 and 0 < row[0] < 12
                and (row[0] % 3 == 1 or (row[0], row[1]) == (11, 5))]
    else:
        rows = list(product(range(8), (1, 3, 5), (0, 1, 2)))
        held = [row for row in rows if (row[0]+2*row[1]+row[2]) % 4 == 1]
    grid = [row for row in rows if row not in held]
    if field_window:
        held.extend((amount, capacity, 2) for capacity, amount in product(NEW_CAPACITIES, range(13)))
    with TemporaryDirectory(prefix="rtm-optional-arguments-") as temp, openapi(numeric) as http_tool, mcp(numeric) as mcp_tool:
        root = Path(temp)
        tools = {"openapi": http_tool, "mcp": mcp_tool}
        scopes = []
        for transport, (schema, baseline, path, *_functions) in tools.items():
            points = [{"payload": request_payload(transport, amount, state, numeric=numeric), "context": {}}
                      for amount, _, state in grid]
            common = {"schema": schema.document, "compound": True, "bounded_forecast": True, "points": points,
                      "instrumentation": CATALOG}
            assert schema.digest != baseline.digest
            control = {**common, "name": f"{transport}-control"}
            if numeric:
                control["presence_paths"] = [path]
            feature = "optional_integer_paths" if numeric else "presence_paths"
            scopes.extend(({**common, "name": f"{transport}-presence", feature: [path]}, control))
        manifest, database = root / "manifest.json", root / "db.sqlite3"
        manifest.write_text(json.dumps({"scopes": scopes}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        for role, token in (("viewer", viewer), ("executor", executor)):
            (root / role).write_text(token)
        common = ("--checkpoint", checkpoint, "--schema-manifest", manifest, "--memory-weights", weights)
        results, replay = {}, []
        approved = tuple(f"{name}-presence" for name in tools)
        versioned = tuple(part for name in approved for part in ("--versioned-execution-scope", name)) if guarded else ()
        capture = (VersionedCaptureTrial(root, external_release, approved, external_reference=FREQUENCY_REFERENCE)
                   if external_release is not None else None)
        options = (*versioned, "--shadow-config", capture.config) if capture is not None else versioned
        with serve(root, common + options, database, viewer, executor, startup_timeout=180) as (process, reader, writer):
            writer.timeout = 120
            for name, tool in tools.items():
                results[name], receipts = exercise(reader, writer, name, tool, grid, held,
                                                   numeric=numeric, guarded=guarded, capture=capture,
                                                   interval=.16 if field_window else 0)
                replay.extend(receipts)
            process.kill()
            assert process.wait(timeout=20) < 0
        with serve(root, common + options, database, viewer, executor, startup_timeout=180) as (_, reader, writer):
            for route, data, response in replay:
                assert reader.request("POST", route, data) == (200, response)
            if capture is not None:
                def physical_count(hooks, attempt):
                    assert hooks["count"]() == len(held)
                    return int(hooks["lookup"](attempt) is not None)

                capture.recover_after_restart(writer, physical_count=physical_count)
        command = (sys.executable, "-m", "rtm_service", "audit-schema", "--db", database, *common)
        audit = json.loads(subprocess.check_output(command, timeout=180))
        assert audit == {name: rev for result in results.values() for name, rev in result["revisions"].items()}
        summary = None
        if capture is not None:
            summary = capture.report() if field_policy is None else capture.report(field_policy)
    passed = all(result["scopes"][f"{name}-presence"]["covered"] >= 12
                 and result["scopes"][f"{name}-presence"]["incorrect"] == 0
                 and result["scopes"][f"{name}-presence"]["brier"] < result["scopes"][f"{name}-control"]["brier"]
                 for name, result in results.items())
    if summary is not None:
        scores = summary["pooledBrier"]
        passed = passed and scores["rtm"] < scores["reference"] and summary["registered"] == 2 * (len(held) + 6)
        if field_window:
            passed = passed and all(summary["metricGates"].values()) and summary["labeled"] == 156 and all(
                result["policyBound"]["matched"] == len(held) for result in results.values())
    if field_policy is not None:
        utility = summary["pairedUtility"]
        passed = (passed and utility["eligible"] == utility["pairedLabels"] == 156 and utility["unresolvedLabels"] == 0
                  and utility["excludedPolicyConflicts"] == 12)
    scenario = (408 if field_policy is not None else 396 if field_window else 395 if external_release is not None
                else 394 if guarded else 393 if numeric else 392)
    return {"run": scenario, "accepted": passed, "results": results,
            "restartReplayed": len(replay), "ledgerAudit": audit,
            **({"capture": summary} if summary is not None else {}),
            "approvedCustomerCases": 0}


if __name__ == "__main__":
    if sys.argv[1:] in (["--stdio"], ["--numeric-stdio"]):
        serve_mcp(sys.argv[1:] == ["--numeric-stdio"])
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--checkpoint", type=Path, required=True)
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--optional-integer", action="store_true")
        parser.add_argument("--guarded", action="store_true")
        parser.add_argument("--external-release")
        parser.add_argument("--field-window", action="store_true")
        parser.add_argument("--field-policy", type=Path)
        args = parser.parse_args()
        if args.guarded and not args.optional_integer:
            parser.error("--guarded requires --optional-integer")
        if args.external_release is not None and not args.guarded:
            parser.error("--external-release requires --guarded")
        if args.field_window and args.external_release is None:
            parser.error("--field-window requires --external-release")
        field_policy = None
        if args.field_policy is not None:
            field_policy = policy_from(decode(args.field_policy.read_bytes()))
            if not args.field_window or PAIRED_UTILITY not in field_policy:
                parser.error("--field-policy requires --field-window and a paired utility gate")
        print(json.dumps(run(args.checkpoint, args.weights, numeric=args.optional_integer, guarded=args.guarded,
                             external_release=args.external_release, field_window=args.field_window,
                             field_policy=field_policy), indent=2))
