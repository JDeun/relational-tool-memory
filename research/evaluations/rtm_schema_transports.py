from collections.abc import Mapping
from contextlib import contextmanager
from functools import partial
from http.client import HTTPConnection
from itertools import product
import json
import os
from pathlib import Path
import signal
import sys
from tempfile import TemporaryFile
from threading import Thread
from time import monotonic

from anyio.from_thread import start_blocking_portal
from jsonschema import ValidationError
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel
from werkzeug.serving import make_server
from werkzeug.wrappers import Request, Response

from rtm_model.tool_schema import ToolSchema
from rtm_unlogged_conditions import brier, run
from tool_transports import QuietHandler


PATH = "/estimate-bundle"
OPERATION = {
    "openapi": "3.1.2",
    "info": {"title": "Bundle estimate", "version": "1"},
    "paths": {PATH: {"post": {"requestBody": {"$ref": "#/components/requestBodies/Estimate"},
                             "responses": {"200": {"description": "accepted"}, "422": {"description": "declined"}}}}},
    "components": {
        "requestBodies": {"Estimate": {"required": True, "content": {"application/json": {
            "schema": {"$ref": "#/components/schemas/Envelope"}}}}},
        "schemas": {
            "Envelope": {"type": "object", "required": ["batch", "cache"], "additionalProperties": False,
                         "properties": {"batch": {"$ref": "#/components/schemas/Batch"}, "cache": {"type": "boolean"}}},
            "Batch": {"type": "object", "required": ["segments", "schedule"],
                      "properties": {"segments": {"type": "array", "items": {"type": "string"}},
                                     "schedule": {"type": "object", "required": ["limit"],
                                                  "properties": {"limit": {"type": "integer", "minimum": 0}}}}},
        },
    },
}


def http_payload(size, limit, mode, marker):
    return {"batch": {"segments": [marker] * size, "schedule": {"limit": limit}}, "cache": mode}


@contextmanager
def http_endpoint():
    public = ToolSchema.from_openapi(OPERATION, PATH, "post")

    @Request.application
    def serve(request):
        if request.path == "/openapi.json" and request.method == "GET":
            return Response(json.dumps(OPERATION), content_type="application/json")
        if request.path != PATH or request.method != "POST":
            return Response(status=404)
        payload = request.get_json()
        if not public.validator.is_valid(payload):
            return Response(status=400)
        batch = payload["batch"]
        reject = len(batch["segments"]) > batch["schedule"]["limit"]
        return Response(status=422 if reject else 200)

    with make_server("127.0.0.1", 0, serve, request_handler=QuietHandler, threaded=True) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()

        def request(method, path, payload=None):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                connection.request(method, path, body=json.dumps(payload) if payload is not None else None,
                                   headers={"Content-Type": "application/json"} if payload is not None else {})
                response = connection.getresponse()
                return response.status, response.read()
            finally:
                connection.close()

        def execute(payload):
            status, _ = request("POST", PATH, payload)
            if status not in (200, 422):
                raise ValueError("HTTP call did not receive a valid tool outcome.")
            return int(status == 422)

        try:
            status, declaration = request("GET", "/openapi.json")
            assert status == 200
            yield ToolSchema.from_openapi(json.loads(declaration), PATH, "post"), execute, None
        finally:
            server.shutdown()
            worker.join()


class Quota(BaseModel):
    ceiling: int


class Parcel(BaseModel):
    pieces: list[str]
    tier: Quota
    expedited: bool


def mcp_payload(size, limit, mode, marker):
    return {"parcel": {"pieces": [marker] * size, "tier": {"ceiling": limit}, "expedited": mode}}


def serve_mcp():
    server = MCPServer("Read-only cargo pricing preview")

    @server.tool()
    def preview(parcel: Parcel) -> dict[str, int]:
        return {"rejected": int(len(parcel.pieces) >= parcel.tier.ceiling)}

    server.run(transport="stdio")


@contextmanager
def mcp_endpoint():
    params = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).resolve()), "--stdio"],
                                   env={"PYTHONPATH": os.environ["PYTHONPATH"], "PYTHONDONTWRITEBYTECODE": "1"})
    with TemporaryFile(mode="w+") as log, start_blocking_portal() as portal:
        client = Client(stdio_client(params, errlog=log))
        with portal.wrap_async_context_manager(client):
            tools = portal.call(client.list_tools).tools
            assert len(tools) == 1
            tool = tools[0]

            def execute(payload):
                response = portal.call(partial(client.call_tool, tool.name, arguments=payload))
                data = response.structured_content
                if response.is_error or not isinstance(data, Mapping) or type(data.get("rejected")) is not int:
                    raise ValueError("MCP call did not receive a valid tool outcome.")
                return data["rejected"]

            yield ToolSchema.from_mcp(tool), execute, client.protocol_version


def exercise(open_tool, payload):
    with open_tool() as (schema, execute, version):
        actions = tuple(product(range(5), range(5), (False, True)))

        def setup(point, marker):
            return payload(*actions[point], marker)

        points = [schema.measure(setup(i, "declared-stage"), context={}) for i in range(len(actions))]
        historical = {i: execute(setup(i, "initial-audit")) for i, (_, limit, mode) in enumerate(actions) if limit == 2 and not mode}
        model, contacted, _ = run(points, historical, lambda i: execute(setup(i, "controlled")))
        evaluation = sorted(set(range(len(points))) - contacted)
        predictions = [model.forecast(i) for i in evaluation]
        expected = [execute(setup(i, "heldout")) for i in evaluation]
        assert model.forecast(len(points)) is None and model.explanation()
        try:
            schema.measure({}, context={})
        except ValidationError:
            pass
        else:
            raise AssertionError("Invalid requests must be excluded before execution.")
        try:
            execute({})
        except ValueError:
            pass
        else:
            raise AssertionError("A call without a valid tool result was treated as evidence.")
        report = {**brier(predictions, expected), "interventions": len(contacted) - len(historical),
                  "schemaSha256": schema.digest, "protocolVersion": version,
                  "verifiedConditions": [{"left": c.name, "operator": c.operator, "right": c.threshold,
                                          "negated": c.invert}
                                         for c in model.explanation() if isinstance(c.threshold, tuple)]}
        revision = model.revision
    try:
        execute(setup(0, "closed-transport"))
    except (OSError, RuntimeError):
        pass
    else:
        raise AssertionError("Closing the transport must not produce an execution outcome.")
    assert model.revision == revision
    return {**report, "closedTransportProducedNoEvidence": True}


def main():
    signal.alarm(300)
    started = monotonic()
    reports = {"openapi": exercise(http_endpoint, http_payload), "mcp": exercise(mcp_endpoint, mcp_payload)}
    try:
        ToolSchema({"$ref": "https://invalid.example/never-fetch.json"})
    except ValueError:
        pass
    else:
        raise AssertionError("Remote schema references must be refused.")
    passed = all(row["brier"] <= 0.02 and row["interventions"] <= 6 for row in reports.values())
    print(json.dumps({"run": 219, "seconds": monotonic() - started, "reports": reports, "remoteRefRejected": True,
                      "invalidToolResponseIgnored": True, "decision": "keep" if passed else "discard"}, indent=2))


if __name__ == "__main__":
    serve_mcp() if "--stdio" in sys.argv else main()
