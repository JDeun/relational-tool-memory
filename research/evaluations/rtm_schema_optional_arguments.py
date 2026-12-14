"""Test omitted and nullable arguments through actual tools and the durable service."""

import argparse
from contextlib import closing, contextmanager
from copy import deepcopy
from functools import partial
from itertools import product
import json
import os
from pathlib import Path
import secrets
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Thread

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
from rtm_schema_release import API, append, event, serve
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
        self.configure(5 if numeric else 3, False)

    def configure(self, capacity, paused):
        levels = (2, 5, 9) if self.numeric else (1, 3, 5)
        if capacity not in levels or type(paused) is not bool:
            raise ValueError("Unregistered fixture policy")
        self.capacity, self.paused = capacity, paused
        return {"configured": True}

    def read_instrument(self, name):
        return {"value": {"capacity": self.capacity, "display": len("compact")}[name]}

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
                       lambda payload: call("POST", PATH, json=payload)["rejected"])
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
                   lambda payload: call("preview", payload)["rejected"])


def answer(reader, name, schema, payload, measurements):
    data = {"payload": payload, "context": {}, "schema_sha256": schema.digest, "measurements": measurements}
    route = f"{API}/{name}/forecast"
    status, response = reader.request("POST", route, data)
    assert status == 200, (status, response)
    return response, (route, data, response)


def observe_tool(tool, payload, row, *, paused=False):
    configure, _read, execute = tool[3:]
    assert configure(row[1], paused) == {"configured": True}
    result = execute(payload)
    assert type(result) is int and result in (0, 1)
    return result


def measure(writer, name, schema, tool, grid, revision):
    configure, read, _execute = tool[3:]
    acquired = []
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
        acquired.append(instrument)
    assert "capacity" in acquired
    return revision, acquired


def exercise(reader, writer, transport, tool, grid, held, *, numeric=False):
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
    return {"scopes": metrics, "instruments": acquired, "initialObservations": len(seeds), "interventions": interventions,
            "withdrawalRestored": True, "revisions": revisions,
            **({"zeroAndOmitted": zero_and_omitted} if numeric else {})}, replay


def run(checkpoint, weights, *, numeric=False):
    if numeric:
        rows = [(n, c, 2) for n, c in product(range(13), (2, 5, 9))]
        rows.extend((0, c, state) for c, state in product((2, 5, 9), (0, 1)))
        held = [row for row in rows if row[2] == 2 and 0 < row[0] < 12
                and (row[0] % 3 == 1 or (row[0], row[1]) == (11, 5))]
    else:
        rows = list(product(range(8), (1, 3, 5), (0, 1, 2)))
        held = [row for row in rows if (row[0]+2*row[1]+row[2]) % 4 == 1]
    grid = [row for row in rows if row not in held]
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
        with serve(root, common, database, viewer, executor, startup_timeout=180) as (process, reader, writer):
            writer.timeout = 120
            for name, tool in tools.items():
                results[name], receipts = exercise(reader, writer, name, tool, grid, held, numeric=numeric)
                replay.extend(receipts)
            process.kill()
            assert process.wait(timeout=20) < 0
        with serve(root, common, database, viewer, executor, startup_timeout=180) as (_, reader, _):
            for route, data, response in replay:
                assert reader.request("POST", route, data) == (200, response)
        command = (sys.executable, "-m", "rtm_service", "audit-schema", "--db", database, *common)
        audit = json.loads(subprocess.check_output(command, timeout=180))
        assert audit == {name: rev for result in results.values() for name, rev in result["revisions"].items()}
    passed = all(result["scopes"][f"{name}-presence"]["covered"] >= 12
                 and result["scopes"][f"{name}-presence"]["incorrect"] == 0
                 and result["scopes"][f"{name}-presence"]["brier"] < result["scopes"][f"{name}-control"]["brier"]
                 for name, result in results.items())
    return {"run": 393 if numeric else 392, "accepted": passed, "results": results,
            "restartReplayed": len(replay), "ledgerAudit": audit,
            "approvedCustomerCases": 0}


if __name__ == "__main__":
    if sys.argv[1:] in (["--stdio"], ["--numeric-stdio"]):
        serve_mcp(sys.argv[1:] == ["--numeric-stdio"])
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--checkpoint", type=Path, required=True)
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--optional-integer", action="store_true")
        args = parser.parse_args()
        print(json.dumps(run(args.checkpoint, args.weights, numeric=args.optional_integer), indent=2))
