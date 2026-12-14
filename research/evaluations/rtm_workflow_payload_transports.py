"""Actual OpenAPI and MCP preview fixtures with repeated nested leaf names."""

from contextlib import contextmanager
from functools import partial
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryFile
from threading import Thread
from typing import Literal

from anyio.from_thread import start_blocking_portal
import httpx
from mcp import Client as MCPClient, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, ConfigDict, Field
from werkzeug.serving import make_server
from werkzeug.wrappers import Request, Response

from rtm_model.tool_schema import ToolSchema
from rtm_schema_optional_arguments import IntakePolicy
from tool_transports import QuietHandler


TOKENS = ("amber", "slate")
MODE = "preview"
PATH = "/preview"
FIELDS = {"openapi": ("review", "quota", "lane"), "mcp": ("freight", "copies", "channel")}


def request_payload(name, amount, channel):
    root, number, lane = FIELDS[name]
    return {root: {number: {"value": amount}, lane: {"value": channel}}, "mode": MODE}


def strict_object(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


@contextmanager
def openapi():
    policy = IntakePolicy(numeric=True)
    document = {"openapi": "3.1.2", "info": {"title": "Archive preview", "version": "1"}, "paths": {
        PATH: {"post": {"requestBody": {"content": {"application/json": {"schema": strict_object({
            "review": strict_object({"quota": strict_object({"value": {"type": "integer", "minimum": 0}}),
                                     "lane": strict_object({"value": {"enum": list(TOKENS)}})}),
            "mode": {"const": MODE}})}}}, "responses": {"200": {"description": "Preview receipt"}}}},
    }}
    declared = ToolSchema.from_openapi(document, PATH, "post")

    def preview(payload):
        return policy.ticket_rejected({"size": 0, "review": payload["review"]["quota"]["value"]})

    @Request.application
    def route(request):
        if (request.method, request.path) == ("GET", "/openapi.json"):
            data = document
        elif (request.method, request.path) == ("GET", "/snapshot"):
            data = policy.snapshot()
        elif (request.method, request.path) == ("GET", "/count"):
            data = policy.operation_count()
        elif (request.method, request.path) == ("POST", "/policy"):
            data = policy.configure(**request.get_json())
        elif request.method == "POST" and request.path in (PATH, "/conditional"):
            body = request.get_json()
            payload = body if request.path == PATH else body["payload"]
            if not declared.validator.is_valid(payload):
                return Response(status=422)
            data = ({"rejected": preview(payload)} if request.path == PATH
                    else policy.conditional(payload, body["policy_version"], body["attempt"], preview))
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

                yield (ToolSchema.from_openapi(call("GET", "/openapi.json"), PATH, "post"),
                       {"configure": lambda capacity, paused: call("POST", "/policy", json={"capacity": capacity, "paused": paused}),
                        "snapshot": lambda: call("GET", "/snapshot"),
                        "count": lambda: call("GET", "/count")["completed"],
                        "execute": lambda payload, version, attempt: call("POST", "/conditional",
                            json={"payload": payload, "policy_version": version, "attempt": attempt})})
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


def serve_mcp():
    policy = IntakePolicy(numeric=True)
    server = MCPServer("Freight preview")

    def rejected(payload):
        return policy.parcel_rejected({"approval": payload["freight"]["copies"]["value"]})

    @server.tool()
    def preview(freight: Freight, mode: Literal["preview"]) -> dict[str, int]:
        return {"rejected": rejected({"freight": freight.model_dump(), "mode": mode})}

    @server.tool()
    def configure(capacity: int, paused: bool) -> dict[str, bool]:
        return policy.configure(capacity, paused)

    @server.tool()
    def snapshot() -> dict[str, object]:
        return policy.snapshot()

    @server.tool()
    def count() -> dict[str, int]:
        return policy.operation_count()

    @server.tool()
    def conditional(freight: Freight, mode: Literal["preview"], policy_version: str, attempt: str) -> dict[str, object]:
        payload = {"freight": freight.model_dump(), "mode": mode}
        return policy.conditional(payload, policy_version, attempt, rejected)

    server.run(transport="stdio")


@contextmanager
def mcp():
    params = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).resolve())],
                                   env={"PYTHONPATH": os.environ["PYTHONPATH"], "PYTHONDONTWRITEBYTECODE": "1"})
    with TemporaryFile(mode="w+") as log, start_blocking_portal() as portal:
        client = MCPClient(stdio_client(params, errlog=log))
        with portal.wrap_async_context_manager(client):
            tool = next(item for item in portal.call(client.list_tools).tools if item.name == "preview")

            def call(name, arguments):
                response = portal.call(partial(client.call_tool, name, arguments=arguments))
                assert not response.is_error and isinstance(response.structured_content, dict), response
                return response.structured_content

            yield (ToolSchema.from_mcp(tool),
                   {"configure": lambda capacity, paused: call("configure", {"capacity": capacity, "paused": paused}),
                    "snapshot": lambda: call("snapshot", {}), "count": lambda: call("count", {})["completed"],
                    "execute": lambda payload, version, attempt: call("conditional",
                        {**payload, "policy_version": version, "attempt": attempt})})


if __name__ == "__main__":
    serve_mcp()
