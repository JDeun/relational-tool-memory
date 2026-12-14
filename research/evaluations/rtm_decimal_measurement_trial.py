"""Evaluate exact minor units learned from real decimal-valued tool calls."""

import argparse
from collections.abc import Mapping
from contextlib import closing, contextmanager
from decimal import Decimal
from functools import partial
from http.client import HTTPConnection
from itertools import product
import json
from math import isfinite
import os
from pathlib import Path
import sys
from tempfile import TemporaryFile
from threading import Thread
from time import monotonic

from anyio.from_thread import start_blocking_portal
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel
from werkzeug.serving import make_server
from werkzeug.wrappers import Request, Response

from rtm_model.discovery import Discovery, Evidence
from rtm_model.qwen import PersistentRTM
from rtm_model.tool_schema import ToolSchema
from rtm_unlogged_conditions import brier
from tool_transports import QuietHandler


VALUES = (-.31, -.17, -.06, .04, .13, .29)
PATH = "/meter-preview"
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["amount", "limit", "deferred"],
          "properties": {"amount": {"type": "number"}, "limit": {"type": "number"}, "deferred": {"type": "boolean"}}}
OPENAPI = {"openapi": "3.1.2", "info": {"title": "Meter preview", "version": "1"},
           "paths": {PATH: {"post": {"requestBody": {"content": {"application/json": {"schema": SCHEMA}}}}}}}


def minor_unit(value):
    if type(value) not in (int, float) or (type(value) is float and not isfinite(value)):
        raise ValueError("The declared measurement requires a finite number.")
    numerator, denominator = Decimal(str(value)).as_integer_ratio()
    scaled, remainder = divmod(100*numerator, denominator)
    if remainder or abs(scaled) > 2**53-1:
        raise ValueError("The value cannot be represented as safe two-place fixed-point units.")
    return scaled


@contextmanager
def http_tool():
    declared = ToolSchema.from_openapi(OPENAPI, PATH, "post")

    @Request.application
    def respond(request):
        if request.method == "GET" and request.path == "/openapi.json":
            return Response(json.dumps(OPENAPI), content_type="application/json")
        if request.path != PATH or request.method != "POST":
            return Response(status=404)
        data = request.get_json()
        if not declared.validator.is_valid(data):
            return Response(status=400)
        rejected = Decimal(str(data["amount"])) > Decimal(str(data["limit"]))
        return Response(status=422 if rejected else 200)

    with make_server("127.0.0.1", 0, respond, request_handler=QuietHandler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()

        def call(method, route, data=None):
            with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=5)) as connection:
                connection.request(method, route, json.dumps(data) if data is not None else None,
                                   {"Content-Type": "application/json"})
                reply = connection.getresponse()
                return reply.status, reply.read()

        def run(data):
            status, _ = call("POST", PATH, data)
            assert status in (200, 422)
            return int(status == 422)

        try:
            status, raw = call("GET", "/openapi.json")
            assert status == 200
            yield ToolSchema.from_openapi(json.loads(raw), PATH, "post"), run, "openapi-http"
        finally:
            server.shutdown()
            worker.join()


class Meter(BaseModel):
    used: float
    ceiling: float
    reserved: bool


def stdio():
    server = MCPServer("Meter retention preview")

    @server.tool()
    def preview(meter: Meter) -> dict[str, int]:
        return {"rejected": int(Decimal(str(meter.used)) >= Decimal(str(meter.ceiling)))}

    server.run(transport="stdio")


@contextmanager
def mcp_tool():
    params = StdioServerParameters(command=sys.executable, args=[__file__, "--stdio"],
                                   env={"PYTHONPATH": os.environ["PYTHONPATH"], "PYTHONDONTWRITEBYTECODE": "1"})
    with TemporaryFile(mode="w+") as log, start_blocking_portal() as portal:
        client = Client(stdio_client(params, errlog=log))
        with portal.wrap_async_context_manager(client):
            tool, = portal.call(client.list_tools).tools

            def run(data):
                response = portal.call(partial(client.call_tool, tool.name, arguments=data))
                value = response.structured_content
                assert not response.is_error and isinstance(value, Mapping) and type(value.get("rejected")) is int
                return value["rejected"]

            yield ToolSchema.from_mcp(tool), run, client.protocol_version


def http_payload(a, b, flag):
    return {"amount": a, "limit": b, "deferred": flag}


def mcp_payload(a, b, flag):
    return {"meter": {"used": a, "ceiling": b, "reserved": flag}}


def measure_at(payload, key):
    for name in key[2:]:
        payload = payload[name]
    return minor_unit(payload)


def tool_trial(factory, payload, paths, decoder):
    with factory() as (schema, execute, protocol):
        all_rows = tuple(product(range(6), range(6), (False, True)))
        held = [row for row in all_rows if row[0] != row[1] and row[1] != 2 and (row[0]+2*row[1]) % 4 == 1]
        approved = [row for row in all_rows if row not in held]

        def inputs(row):
            left, right, mode = row
            return payload(VALUES[left], VALUES[right], mode)

        def measured(row):
            raw = inputs(row)
            ordinary = schema.measure(raw, context={})
            return {**ordinary, **{key: measure_at(raw, key) for key in paths}}

        plain = [schema.measure(inputs(row), context={}) for row in approved]
        assert all(all(key not in row for key in paths) for row in plain)
        memory = Discovery([measured(row) for row in approved], bounded_forecast=True)
        for i, (a, b, mode) in enumerate(approved):
            if a != 2 and b == 2 and not mode:
                memory.observe(f"seed-{i}", Evidence(i, execute(inputs(approved[i]))))
        initial = memory.revision
        while (plan := memory.plan()) is not None and memory.revision-initial < 12:
            memory.record(f"probe-{plan.point}", plan, execute(inputs(approved[plan.point])))
        guesses = [memory.forecast_new(measured(row)) for row in held]
        predictions = [decoder[guess] if guess is not None else None for guess in guesses]
        actual = [execute(inputs(row)) for row in held]
        wrong = sum(value is not None and int(value >= .5) != expected
                    for value, expected in zip(predictions, actual, strict=True))
        return {**brier(predictions, actual), "wrong": wrong, "approved": len(approved), "protocol": protocol,
                "schema_sha256": schema.digest, "actual_interventions": memory.revision-initial,
                "numeric_channels_absent_in_baseline": len(paths)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    assert [minor_unit(x) for x in (-.31, -.0, .29, 1e-2, -2)] == [-31, 0, 29, 1, -200]
    invalid = (.001, 1.005, 2.0**54, float("inf"), True)
    for value in invalid:
        try:
            minor_unit(value)
        except ValueError:
            continue
        raise AssertionError("An invalid numeric measurement was normalized.")
    started = monotonic()
    model = PersistentRTM.load(args.checkpoint, args.weights, scope="decimal-transport-308", warmup=False)
    decoder = model.decode_schema_outcomes()
    rows = {"openapi": tool_trial(http_tool, http_payload, (("value", "request", "amount"), ("value", "request", "limit")), decoder),
            "mcp": tool_trial(mcp_tool, mcp_payload, (("value", "request", "meter", "used"), ("value", "request", "meter", "ceiling")), decoder)}
    passed = all(row["covered"] == row["queries"] == 12 and row["wrong"] == 0 and row["brier"] <= .02
                 and row["actual_interventions"] > 0 for row in rows.values())
    print(json.dumps({"run": 308, "decision": "product-candidate" if passed else "discard", "tools": rows,
                      "invalid_values_rejected": len(invalid), "seconds": monotonic()-started,
                      "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    stdio() if "--stdio" in sys.argv else main()
