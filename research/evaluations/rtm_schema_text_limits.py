"""Probe Unicode length policies over actual OpenAPI and MCP transports."""

import argparse
from contextlib import ExitStack, closing, contextmanager
from functools import partial
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryFile
from threading import Thread
from unicodedata import normalize

from anyio.from_thread import start_blocking_portal
import httpx
from jsonschema import Draft202012Validator
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel
from werkzeug.serving import make_server
from werkzeug.wrappers import Request, Response

from rtm_model.tool_schema import ToolSchema
from tool_transports import QuietHandler


PATH = "/preview-text"
TEXT_PATH = ["submission", "text"]
OPENAPI = {"openapi": "3.1.2", "info": {"title": "Text submission preview", "version": "1"},
           "paths": {PATH: {"post": {"requestBody": {"content": {"application/json": {
               "schema": {"type": "object", "properties": {"submission": {"$ref": "#/components/schemas/Submission"}},
                          "required": ["submission"]}}}}, "responses": {"200": {"description": "Decision"}}}}},
           "components": {"schemas": {"Submission": {"type": "object", "properties": {
               "text": {"type": ["string", "null"]}}, "required": []}}}}
CATALOG = {"purpose": "Determine the enforced submission size limit under the current policy.",
           "channels": {"limit": "Read the enforced maximum submission size under the current policy.",
                        "display": "Read the decorative heading size from the provider's settings display."}}
NAMES = ("utf8", "normalized", "utf16", "codepoint")


def payload(text):
    return {"submission": {"text": text}}


class Submission(BaseModel):
    text: str | None = None


class TextPolicy:
    def __init__(self, mode):
        self.mode = mode
        self.configure(7, False)

    def configure(self, limit, paused):
        if limit not in (5, 7, 9) or type(paused) is not bool:
            raise ValueError("Expected an approved test limit and a Boolean pause value.")
        self.limit, self.paused = limit, paused
        return {"configured": True}

    def measure(self, name):
        return {"value": {"limit": self.limit, "display": len("heading")}[name]}

    def rejected(self, text):
        if self.paused:
            return 1
        if text is None:
            return 0
        if self.mode == "utf16":
            return int(not Draft202012Validator({"maximum": 2*self.limit}).is_valid(len(text.encode("utf-16-le"))))
        if self.mode == "codepoint":
            return int(not Draft202012Validator({"maxLength": self.limit}).is_valid(text))
        with closing(sqlite3.connect(":memory:")) as database:
            database.create_function("nfc", 1, partial(normalize, "NFC"), deterministic=True)
            definition = ("CREATE TABLE intake(value TEXT NOT NULL, limit_n INTEGER, "
                          "CHECK(length(CAST(nfc(value) AS BLOB)) <= limit_n))" if self.mode == "normalized" else
                          "CREATE TABLE intake(value TEXT NOT NULL, limit_n INTEGER, "
                          "CHECK(length(CAST(value AS BLOB)) <= limit_n))")
            database.execute(definition)
            try:
                database.execute("INSERT INTO intake VALUES (?, ?)", (text, self.limit))
            except sqlite3.IntegrityError:
                return 1
        return 0


@contextmanager
def http_tool(mode):
    policy = TextPolicy(mode)
    declared = ToolSchema.from_openapi(OPENAPI, PATH, "post")

    @Request.application
    def handle(request):
        if request.path == "/openapi.json" and request.method == "GET":
            reply = OPENAPI
        elif request.path == "/configuration" and request.method == "POST":
            reply = policy.configure(**request.get_json())
        elif request.path == "/measure" and request.method == "GET":
            reply = policy.measure(request.args["channel"])
        elif request.path == PATH and request.method == "POST":
            data = request.get_json()
            if not declared.validator.is_valid(data):
                return Response(status=400)
            reply = {"rejected": policy.rejected(data["submission"].get("text"))}
        else:
            return Response(status=404)
        return Response(json.dumps(reply), content_type="application/json")

    with make_server("127.0.0.1", 0, handle, request_handler=QuietHandler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False) as client:
                def call(method, path, **kwargs):
                    answer = client.request(method, path, **kwargs)
                    answer.raise_for_status()
                    return answer.json()

                schema = ToolSchema.from_openapi(call("GET", "/openapi.json"), PATH, "post")
                yield (schema, lambda text: call("POST", PATH, json=payload(text))["rejected"],
                       lambda limit, paused=False: call("POST", "/configuration", json={"limit": limit, "paused": paused}),
                       lambda name: call("GET", "/measure", params={"channel": name})["value"])
        finally:
            server.shutdown()
            worker.join()


def mcp_service(mode):
    policy, server = TextPolicy(mode), MCPServer("Document intake preview")

    @server.tool()
    def preview(submission: Submission) -> dict[str, int]:
        return {"rejected": policy.rejected(submission.text)}

    @server.tool()
    def configure(limit: int, paused: bool) -> dict[str, bool]:
        return policy.configure(limit, paused)

    @server.tool()
    def measure(name: str) -> dict[str, int]:
        return policy.measure(name)

    server.run(transport="stdio")


@contextmanager
def mcp_tool(mode):
    params = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).resolve()), "--stdio", mode],
                                   env={"PYTHONPATH": os.environ["PYTHONPATH"], "PYTHONDONTWRITEBYTECODE": "1"})
    with TemporaryFile(mode="w+") as log, start_blocking_portal() as portal:
        client = Client(stdio_client(params, errlog=log))
        with portal.wrap_async_context_manager(client):
            tool = next(tool for tool in portal.call(client.list_tools).tools if tool.name == "preview")

            def call(name, **kwargs):
                answer = portal.call(partial(client.call_tool, name, arguments=kwargs))
                assert not answer.is_error, answer
                return answer.structured_content

            yield (ToolSchema.from_mcp(tool), lambda text: call("preview", **payload(text))["rejected"],
                   lambda limit, paused=False: call("configure", limit=limit, paused=paused),
                   lambda name: call("measure", name=name)["value"])


def open_tools(stack):
    return {name: stack.enter_context(factory(name))
            for name, factory in zip(NAMES, (http_tool, http_tool, mcp_tool, mcp_tool), strict=True)}


def reproduce():
    with ExitStack() as stack:
        tools = open_tools(stack)
        report = {}
        for name, differing in zip(NAMES, ("한"*4, "é"*4, "😀"*4, "😀"*4), strict=True):
            schema, execute, configure, _ = tools[name]
            assert configure(7) == {"configured": True}
            first = "a"*4
            assert schema.measure(payload(first), context={}) == schema.measure(payload(differing), context={})
            pair = [execute(first), execute(differing)]
            assert pair == ([0, 0] if name == "codepoint" else [0, 1])
            report[name] = {"sameLegacyMeasurement": True, "outcomes": pair}
        raw = [tools["utf8"][1](text) for text in ("é"*3, "e\u0301"*3)]
        normalized = [tools["normalized"][1](text) for text in ("e\u0301"*3, "한"*3)]
        assert raw == normalized == [0, 1]
        return {"run": 410, "reproduced": True, "scopes": report,
                "sameNfcLengthOutcomes": raw, "sameRawByteLengthOutcomes": normalized,
                "approvedCustomerCases": 0}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        mcp_service(sys.argv[2])
    else:
        parser = argparse.ArgumentParser()
        parser.parse_args()
        print(json.dumps(reproduce(), indent=2))
