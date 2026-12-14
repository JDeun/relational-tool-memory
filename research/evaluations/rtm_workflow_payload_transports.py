"""Actual OpenAPI and MCP preview fixtures with repeated nested leaf names."""

from contextlib import closing, contextmanager
from functools import partial
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryFile
from threading import Thread
from typing import Annotated, Literal

from anyio.from_thread import start_blocking_portal
import httpx
from jsonschema import Draft202012Validator
from mcp import Client as MCPClient, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, ConfigDict, Field
from werkzeug.serving import make_server
from werkzeug.wrappers import Request, Response

from rtm_model.tool_schema import ToolSchema
from rtm_service.versioned_execution import request_identity
from rtm_schema_optional_arguments import IntakePolicy
from tool_transports import QuietHandler


TOKENS = ("amber", "slate")
MODE = "preview"
PATH = "/preview"
FIELDS = {"openapi": ("review", "quota", "lane"), "mcp": ("freight", "copies", "channel")}
REGIONAL_LIMITS = {"openapi": {"north": 3, "south": 7}, "mcp": {"north": 4, "south": 8}}
SITE_PATTERN = "^(north|south)$"
Site = Annotated[str, Field(pattern=SITE_PATTERN)]


def request_payload(name, amount, channel, *, site=None):
    root, number, lane = FIELDS[name]
    request = {root: {number: {"value": amount}, lane: {"value": channel}}, "mode": MODE}
    if site is not None:
        request["site"] = site
    return request


def strict_object(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


class RegionalPolicy(IntakePolicy):
    def __init__(self, transport):
        self.transport = transport
        self.switched = False
        super().__init__(numeric=True)

    def switch_lanes(self):
        with self.lock:
            self.switched = not self.switched
            self.generation += 1
        return {"switched": True}

    def measurement(self, site, name):
        with self.lock:
            return {"value": {"capacity": REGIONAL_LIMITS[self.transport][site] + self.capacity - 5,
                              "display": len("compact")}[name]}

    def regional_snapshot(self, site):
        with self.lock:
            return {"policy_version": f"policy-{self.generation}",
                    "measurements": {name: self.measurement(site, name)["value"] for name in ("capacity", "display")}}

    def execution_receipt(self, attempt):
        with self.lock:
            if attempt not in self.executions:
                return None
            (payload, _), receipt = self.executions[attempt]
            return {**receipt, "scope": self.transport, "request_sha256": request_identity(json.loads(payload), {})}

    def confirmed(self, payload, version, attempt):
        result = self.conditional(payload, version, attempt, self.regional_rejection)
        return self.execution_receipt(attempt) if result["status"] == "completed" else result

    def regional_rejection(self, payload):
        root, count, lane = FIELDS[self.transport]
        amount = payload[root][count]["value"]
        chosen = payload[root][lane]["value"]
        limit = self.measurement(payload["site"], "capacity")["value"]
        limited = TOKENS[int(self.switched) if self.transport == "openapi" else int(not self.switched)]
        if self.transport == "openapi":
            with closing(sqlite3.connect(":memory:")) as db:
                db.execute("""CREATE TABLE preview(copies INTEGER, lane TEXT, quota INTEGER, limited TEXT,
                           CHECK(lane <> limited OR copies <= quota))""")
                try:
                    db.execute("INSERT INTO preview VALUES (?, ?, ?, ?)", (amount, chosen, limit, limited))
                except sqlite3.IntegrityError:
                    return 1
            return 0
        guard = {"if": {"properties": {"lane": {"const": limited}}},
                 "then": {"properties": {"copies": {"exclusiveMaximum": limit}}}}
        return int(not Draft202012Validator(guard).is_valid({"copies": amount, "lane": chosen}))


@contextmanager
def openapi(*, regional=False, execution_receipts=False):
    if execution_receipts and not regional:
        raise ValueError("Execution receipts require the regional fixture.")
    policy = RegionalPolicy("openapi") if regional else IntakePolicy(numeric=True)
    properties = {"review": strict_object({"quota": strict_object({"value": {"type": "integer", "minimum": 0}}),
                                          "lane": strict_object({"value": {"enum": list(TOKENS)}})}),
                  "mode": {"const": MODE}}
    if regional:
        properties["site"] = {"type": "string", "pattern": SITE_PATTERN}
    document = {"openapi": "3.1.2", "info": {"title": "Archive preview", "version": "1"}, "paths": {
        PATH: {"post": {"requestBody": {"content": {"application/json": {"schema": strict_object(properties)}}},
                        "responses": {"200": {"description": "Preview receipt"}}}},
    }}
    declared = ToolSchema.from_openapi(document, PATH, "post")

    def preview(payload):
        return (policy.regional_rejection(payload) if regional
                else policy.ticket_rejected({"size": 0, "review": payload["review"]["quota"]["value"]}))

    @Request.application
    def route(request):
        if (request.method, request.path) == ("GET", "/openapi.json"):
            data = document
        elif (request.method, request.path) == ("GET", "/snapshot"):
            data = policy.snapshot()
        elif regional and (request.method, request.path) == ("POST", "/snapshot"):
            data = policy.regional_snapshot(request.get_json()["site"])
        elif regional and (request.method, request.path) == ("POST", "/measure"):
            data = policy.measurement(**request.get_json())
        elif regional and (request.method, request.path) == ("POST", "/switch"):
            data = policy.switch_lanes()
        elif execution_receipts and (request.method, request.path) == ("POST", "/attempt"):
            data = {"receipt": policy.execution_receipt(request.get_json()["attempt"])}
        elif (request.method, request.path) == ("GET", "/count"):
            data = policy.operation_count()
        elif (request.method, request.path) == ("POST", "/policy"):
            data = policy.configure(**request.get_json())
        elif request.method == "POST" and request.path in (PATH, "/conditional"):
            body = request.get_json()
            payload = body if request.path == PATH else body["payload"]
            if not declared.validator.is_valid(payload):
                return Response(status=422)
            if request.path == PATH:
                data = {"rejected": preview(payload)}
            elif execution_receipts:
                data = policy.confirmed(payload, body["policy_version"], body["attempt"])
            else:
                data = policy.conditional(payload, body["policy_version"], body["attempt"], preview)
        else:
            return Response(status=404)
        return Response(json.dumps(data), content_type="application/json")

    with make_server("127.0.0.1", 0, route, request_handler=QuietHandler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False) as client:
                def call(method, path, **options):
                    response = client.request(method, path, **options)
                    response.raise_for_status()
                    return response.json()

                regional_hooks = ({"snapshot": lambda payload: call("POST", "/snapshot", json={"site": payload["site"]}),
                                   "measure": lambda site, name: call("POST", "/measure", json={"site": site, "name": name})["value"],
                                   "switch": lambda: call("POST", "/switch")}
                                  if regional else {})
                if execution_receipts:
                    regional_hooks["lookup"] = lambda attempt: call("POST", "/attempt", json={"attempt": attempt})["receipt"]
                yield (ToolSchema.from_openapi(call("GET", "/openapi.json"), PATH, "post", categorical=regional),
                       {"configure": lambda capacity, paused: call("POST", "/policy", json={"capacity": capacity, "paused": paused}),
                        "snapshot": lambda: call("GET", "/snapshot"),
                        "count": lambda: call("GET", "/count")["completed"],
                        "execute": lambda payload, version, attempt: call("POST", "/conditional",
                            json={"payload": payload, "policy_version": version, "attempt": attempt}), **regional_hooks})
        finally:
            server.shutdown()
            worker.join()


class Copies(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    value: int = Field(ge=0)


class Channel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    value: Literal["amber", "slate"]


class Freight(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    copies: Copies
    channel: Channel


def serve_mcp(*, regional=False, execution_receipts=False):
    policy = RegionalPolicy("mcp") if regional else IntakePolicy(numeric=True)
    server = MCPServer("Freight preview")

    def rejected(payload):
        return policy.parcel_rejected({"approval": payload["freight"]["copies"]["value"]})

    @server.tool()
    def configure(capacity: int, paused: bool) -> dict[str, bool]:
        return policy.configure(capacity, paused)

    @server.tool()
    def count() -> dict[str, int]:
        return policy.operation_count()

    if regional:
        @server.tool()
        def preview(freight: Freight, mode: Literal["preview"], site: Site) -> dict[str, int]:
            return {"rejected": policy.regional_rejection({"freight": freight.model_dump(), "mode": mode, "site": site})}

        @server.tool()
        def snapshot(site: Site) -> dict[str, object]:
            return policy.regional_snapshot(site)

        @server.tool()
        def measure(site: Site, name: str) -> dict[str, int]:
            return policy.measurement(site, name)

        @server.tool()
        def switch() -> dict[str, bool]:
            return policy.switch_lanes()

        @server.tool()
        def conditional(freight: Freight, mode: Literal["preview"], site: Site,
                        policy_version: str, attempt: str) -> dict[str, object]:
            payload = {"freight": freight.model_dump(), "mode": mode, "site": site}
            if execution_receipts:
                return policy.confirmed(payload, policy_version, attempt)
            return policy.conditional(payload, policy_version, attempt, policy.regional_rejection)

        if execution_receipts:
            @server.tool()
            def read_attempt(attempt: str) -> dict[str, object]:
                return {"receipt": policy.execution_receipt(attempt)}
    else:
        @server.tool()
        def preview(freight: Freight, mode: Literal["preview"]) -> dict[str, int]:
            return {"rejected": rejected({"freight": freight.model_dump(), "mode": mode})}

        @server.tool()
        def snapshot() -> dict[str, object]:
            return policy.snapshot()

        @server.tool()
        def conditional(freight: Freight, mode: Literal["preview"], policy_version: str, attempt: str) -> dict[str, object]:
            payload = {"freight": freight.model_dump(), "mode": mode}
            return policy.conditional(payload, policy_version, attempt, rejected)

    server.run(transport="stdio")


@contextmanager
def mcp(*, regional=False, execution_receipts=False):
    if execution_receipts and not regional:
        raise ValueError("Execution receipts require the regional fixture.")
    arguments = [str(Path(__file__).resolve()), *(('--regional',) if regional else ()),
                 *(('--execution-receipts',) if execution_receipts else ())]
    params = StdioServerParameters(command=sys.executable, args=arguments,
                                   env={"PYTHONPATH": os.environ["PYTHONPATH"], "PYTHONDONTWRITEBYTECODE": "1"})
    with TemporaryFile(mode="w+") as log, start_blocking_portal() as portal:
        client = MCPClient(stdio_client(params, errlog=log))
        with portal.wrap_async_context_manager(client):
            tool = next(item for item in portal.call(client.list_tools).tools if item.name == "preview")

            def call(name, arguments):
                response = portal.call(partial(client.call_tool, name, arguments=arguments))
                assert not response.is_error and isinstance(response.structured_content, dict), response
                return response.structured_content

            regional_hooks = ({"snapshot": lambda payload: call("snapshot", {"site": payload["site"]}),
                               "measure": lambda site, name: call("measure", {"site": site, "name": name})["value"],
                               "switch": lambda: call("switch", {})}
                              if regional else {})
            if execution_receipts:
                regional_hooks["lookup"] = lambda attempt: call("read_attempt", {"attempt": attempt})["receipt"]
            yield (ToolSchema.from_mcp(tool, categorical=regional),
                   {"configure": lambda capacity, paused: call("configure", {"capacity": capacity, "paused": paused}),
                    "snapshot": lambda: call("snapshot", {}), "count": lambda: call("count", {})["completed"],
                    "execute": lambda payload, version, attempt: call("conditional",
                        {**payload, "policy_version": version, "attempt": attempt}), **regional_hooks})


if __name__ == "__main__":
    serve_mcp(regional="--regional" in sys.argv, execution_receipts="--execution-receipts" in sys.argv)
