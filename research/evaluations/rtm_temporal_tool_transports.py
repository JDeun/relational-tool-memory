"""Verify repeated temporal changes through real OpenAPI HTTP and MCP stdio tools."""

import argparse
from collections.abc import Mapping
from contextlib import ExitStack, closing, contextmanager
from functools import partial
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import secrets
import signal
from statistics import mean
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Thread
from time import monotonic

from anyio.from_thread import start_blocking_portal
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel
from werkzeug.serving import make_server
from werkzeug.wrappers import Request, Response

from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import API, append, event, serve
from rtm_temporal_confirmation import execute
from rtm_temporal_product import open_tool
from rtm_unlogged_conditions import brier
from tool_transports import QuietHandler


COUNT = 48
OPERATION = "/preview-dispatch"
ENVELOPE = {
    "type": "object", "required": ["dispatch"], "additionalProperties": False,
    "properties": {"dispatch": {"$ref": "#/components/schemas/Dispatch"}},
}
OPENAPI = {"openapi": "3.1.2", "info": {"title": "Dispatch preview", "version": "1"},
           "paths": {OPERATION: {"post": {"requestBody": {"content": {"application/json": {"schema": ENVELOPE}}},
                                          "responses": {"200": {"description": "accepted"},
                                                        "422": {"description": "rejected"}}}}},
           "components": {"schemas": {"Dispatch": {"type": "object", "required": ["units"],
                                                    "properties": {"units": {"type": "integer", "minimum": 0}}}}}}


def check(cap_file, units):
    with closing(open_tool({"cap": int(cap_file.read_text()), "forbidden": -1})) as tool:
        return execute(tool, units)


@contextmanager
def http_tool(cap_file):
    validator = ToolSchema.from_openapi(OPENAPI, OPERATION, "post").validator

    @Request.application
    def respond(request):
        if request.path == "/openapi.json":
            return Response(json.dumps(OPENAPI), content_type="application/json")
        if request.path != OPERATION or request.method != "POST":
            return Response(status=404)
        payload = request.get_json()
        if not validator.is_valid(payload):
            return Response(status=400)
        return Response(status=422 if check(cap_file, payload["dispatch"]["units"]) else 200)

    with make_server("127.0.0.1", 0, respond, request_handler=QuietHandler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()

        def request(method, path, data=None):
            with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=5)) as connection:
                connection.request(method, path, None if data is None else json.dumps(data),
                                   {"Content-Type": "application/json"})
                response = connection.getresponse()
                return response.status, response.read()

        def call(data):
            status, _ = request("POST", OPERATION, data)
            assert status in (200, 422)
            return int(status == 422)

        try:
            status, raw = request("GET", "/openapi.json")
            assert status == 200
            yield ToolSchema.from_openapi(json.loads(raw), OPERATION, "post"), call, "openapi-http"
        finally:
            server.shutdown()
            worker.join()


class Parcel(BaseModel):
    count: int


class Preview(BaseModel):
    parcel: Parcel


def serve_tool(cap_file):
    server = MCPServer("Parcel preview")

    @server.tool()
    def preview(request: Preview) -> dict[str, int]:
        return {"rejected": check(cap_file, request.parcel.count)}

    server.run(transport="stdio")


@contextmanager
def mcp_tool(cap_file):
    params = StdioServerParameters(command=sys.executable, args=[__file__, "--stdio", str(cap_file)],
                                   env={"PYTHONPATH": os.environ["PYTHONPATH"], "PYTHONDONTWRITEBYTECODE": "1"})
    with TemporaryFile(mode="w+") as logfile, start_blocking_portal() as portal:
        client = Client(stdio_client(params, errlog=logfile))
        with portal.wrap_async_context_manager(client):
            tool, = portal.call(client.list_tools).tools

            def call(data):
                response = portal.call(partial(client.call_tool, tool.name, arguments=data))
                value = response.structured_content
                if response.is_error or not isinstance(value, Mapping) or type(value.get("rejected")) is not int:
                    raise RuntimeError("The MCP tool did not return an observed outcome.")
                return value["rejected"]

            yield ToolSchema.from_mcp(tool), call, client.protocol_version


def activity(boundary):
    return (1, 45, boundary - 2, boundary + 2, boundary - 3, boundary + 3, 3, 44, 5, 42, 6, 40, 7, 39, 8, 38)


class Scope:
    def __init__(self, name, index, factory, make, caps, folder):
        self.name, self.factory, self.make, self.caps = name, factory, make, caps
        self.cap_file = folder / name
        self.cap_file.write_text(str(caps[0]))
        with factory(self.cap_file) as (schema, _, protocol):
            self.schema, self.protocol = schema, protocol
        self.seed = (0, caps[0], caps[0] + 1, COUNT - 1)
        left = set(range(COUNT)) - set(self.seed) - set(activity(caps[0])) - set(activity(caps[1]))
        self.held = sorted(point for point in left if (point + index) % 3 == 0)
        self.refine = sorted(left - set(self.held))
        self.revision = 0
        self.prior_plan = None

    def forecasts(self, reader):
        results = []
        for point in self.held:
            code, result = reader.request("POST", f"{API}/{self.name}/forecast",
                                          {"schema_sha256": self.schema.digest, "payload": self.make(point), "context": {}})
            assert code == 200
            results.append(result.get("probability"))
        return results

    def status(self, writer):
        code, result = writer.request("GET", f"{API}/{self.name}/temporal-plan")
        assert code == 200 and result["revision"] == self.revision
        return result

    def send(self, writer, kind, **details):
        receipt = event(self.schema, f"execution-{self.revision}", self.revision, kind, **details)
        self.revision = append(writer, self.name, receipt)["revision"]

    def run(self, reader, writer):
        with self.factory(self.cap_file) as (_, invoke, _):
            for point in self.seed:
                self.send(writer, "observe", point=point, rejected=invoke(self.make(point)))
        return [self.advance(reader, writer, epoch) for epoch in (1, 2)]

    def advance(self, reader, writer, epoch):
        prior = self.forecasts(reader)
        self.cap_file.write_text(str(self.caps[epoch]))
        lost = False
        stale = False
        refinements = 0
        with ExitStack() as transport:
            _, invoke, _ = transport.enter_context(self.factory(self.cap_file))
            for point in activity(self.caps[epoch-1]):
                self.send(writer, "observe", point=point, rejected=invoke(self.make(point)))
                state = self.status(writer)
                while state["plan"] is not None:
                    plan = state["plan"]
                    candidate = plan["point"]
                    assert candidate not in self.held
                    if plan["kind"] == "refine":
                        assert candidate in self.refine
                        refinements += 1
                    if epoch == 1 and not lost:
                        transport.close()
                        try:
                            invoke(self.make(candidate))
                        except (OSError, RuntimeError):
                            lost = self.status(writer) == state
                        assert lost
                        restored, invoke, _ = transport.enter_context(self.factory(self.cap_file))
                        assert restored.digest == self.schema.digest
                        self.prior_plan = plan["plan_sha256"]
                    if epoch == 2 and not stale:
                        wrong = event(self.schema, "old-epoch-plan", self.revision, "temporal_result",
                                      point=candidate, rejected=1, plan_sha256=self.prior_plan)
                        status, answer = writer.request("POST", f"{API}/{self.name}/events", wrong)
                        stale = status == 409 and answer["error"] == "stale_temporal_plan" and self.status(writer) == state
                        assert stale
                    actual = invoke(self.make(candidate))
                    self.send(writer, "temporal_result", point=candidate, rejected=actual, plan_sha256=plan["plan_sha256"])
                    state = self.status(writer)
            current = self.forecasts(reader)
            actuals = [invoke(self.make(point)) for point in self.held]
        return {"tool": self.name, "protocol": self.protocol, "expected_epoch": epoch, "epoch": state["epoch"],
                "phase": state["phase"], "results": len(self.held), "refinements": refinements,
                "transport_failure_recovered": lost, "previous_plan_rejected": stale,
                "prior": brier(prior, actuals), "current": brier(current, actuals)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    signal.alarm(300)
    start = monotonic()
    with TemporaryDirectory(prefix="rtm-causal-transports-") as temp:
        directory = Path(temp)
        database = directory / "evidence.sqlite3"
        manifest = directory / "manifest.json"
        scopes = [
            Scope("dispatch", 0, http_tool, lambda n: {"dispatch": {"units": n}}, (20, 30, 12), directory),
            Scope("parcel", 1, mcp_tool, lambda n: {"request": {"parcel": {"count": n}}}, (24, 14, 34), directory),
        ]
        manifest.write_text(json.dumps({"scopes": [
            {"name": scope.name, "schema": scope.schema.document, "compound": False,
             "points": [{"payload": scope.make(point), "context": {}} for point in range(COUNT)],
             "temporal_probe_points": scope.refine} for scope in scopes
        ]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        for name, token in (("viewer", viewer), ("executor", executor)):
            (directory / name).write_text(token)
        common = ("--checkpoint", str(args.checkpoint), "--memory-weights", str(args.weights),
                  "--schema-manifest", str(manifest))
        with serve(directory, common, database, viewer, executor) as (_, read, write):
            rows = [row for scope in scopes for row in scope.run(read, write)]
    gain = mean(row["prior"]["brier"] - row["current"]["brier"] for row in rows)
    passed = (all(row["epoch"] == row["expected_epoch"] and row["phase"] == "active"
                  and row["current"]["brier"] <= .08 and row["refinements"] <= 4 for row in rows)
              and sum(row["results"] for row in rows) >= 16 and gain >= .10
              and sum(row["transport_failure_recovered"] for row in rows) == 2
              and sum(row["previous_plan_rejected"] for row in rows) == 2)
    print(json.dumps({"run": 268, "decision": "keep" if passed else "discard", "seconds": monotonic() - start,
                      "mean_brier_gain": gain, "stages": rows}, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--stdio":
        serve_tool(Path(sys.argv[2]))
    else:
        main()
