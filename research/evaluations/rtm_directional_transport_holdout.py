"""Evaluate frozen signed memory through actual OpenAPI HTTP and MCP stdio tools."""

import argparse
from contextlib import closing, contextmanager
from functools import partial
from hashlib import file_digest
from http.client import HTTPConnection
import json
import os
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryFile
from threading import Thread
from time import monotonic
from typing import Any

from anyio.from_thread import start_blocking_portal
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel
from safetensors.torch import load_file
from werkzeug.serving import make_server
from werkzeug.wrappers import Request, Response

from rtm_directional_relation_write import DirectionalMemory
from rtm_discovered_learned_memory import PROFILES, policy_source
from rtm_gated_discovered_memory import native_variant
from rtm_model.memory import RelationMemory
from rtm_model.qwen import PersistentRTM
from rtm_model.tool_schema import ToolSchema
from rtm_train_discovered_memory import episode, evaluate
from tool_transports import QuietHandler


SPLIT = "openapi-mcp-336"
ENDPOINT = "/preview"


class Payload(BaseModel):
    world: int
    kind: int
    profile: str
    malformed: int
    marker: str


OPENAPI = {"openapi": "3.1.0", "info": {"title": "Read-only parser preview", "version": "1"}, "paths": {ENDPOINT: {
    "post": {"requestBody": {"content": {"application/json": {"schema": Payload.model_json_schema()}}}}
}}}


def actual(world, kind, profile, malformed, marker):
    defaults, effects, _, _ = episode(SPLIT, world)
    with closing(policy_source()) as source:
        return int(native_variant(source, kind, profile, malformed, defaults, effects, marker))


@contextmanager
def http_tool(resolve=actual, *, published=OPENAPI, endpoint=ENDPOINT, structured=False):
    schema = ToolSchema.from_openapi(published, endpoint, "post")

    @Request.application
    def app(request):
        if request.method == "GET" and request.path == "/openapi.json":
            return Response(json.dumps(published), content_type="application/json")
        if request.method != "POST" or request.path != endpoint:
            return Response(status=404)
        body = request.get_json()
        if not schema.validator.is_valid(body):
            return Response(status=400)
        outcome = resolve(**body)
        if structured:
            return Response(json.dumps(outcome), content_type="application/json")
        return Response(status=422 if outcome else 200)

    with make_server("127.0.0.1", 0, app, request_handler=QuietHandler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def call(method, route, body=None):
            with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=5)) as conn:
                conn.request(method, route, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
                reply = conn.getresponse()
                return reply.status, reply.read()

        def execute(body):
            assert declared.validator.is_valid(body)
            status, raw = call("POST", endpoint, body)
            if structured:
                assert status == 200
                return json.loads(raw)
            assert status in (200, 422)
            return int(status == 422)

        try:
            status, raw = call("GET", "/openapi.json")
            assert status == 200
            declared = ToolSchema.from_openapi(json.loads(raw), endpoint, "post")
            yield execute
        finally:
            server.shutdown()
            thread.join()


def stdio(resolve=actual, *, name="Read-only parser preview", structured=False, payload_model=Payload):
    server = MCPServer(name)

    if structured:
        @server.tool(structured_output=True)
        def preview(payload: payload_model) -> dict[str, Any]:
            return resolve(**payload.model_dump(exclude_unset=True))
    else:
        @server.tool()
        def preview(payload: Payload) -> dict[str, int]:
            return {"rejected": resolve(**payload.model_dump())}

    server.run(transport="stdio")


@contextmanager
def mcp_tool(script=__file__, *, arguments=(), structured=False):
    params = StdioServerParameters(command=sys.executable, args=[script, "--stdio", *arguments],
                                   env={"PYTHONPATH": os.environ["PYTHONPATH"], "PYTHONDONTWRITEBYTECODE": "1"})
    with TemporaryFile(mode="w+") as log, start_blocking_portal() as portal:
        client = Client(stdio_client(params, errlog=log))
        with portal.wrap_async_context_manager(client):
            tool, = portal.call(client.list_tools).tools
            schema = ToolSchema.from_mcp(tool)

            def execute(body):
                wrapped = {"payload": body}
                assert schema.validator.is_valid(wrapped)
                reply = portal.call(partial(client.call_tool, tool.name, arguments=wrapped))
                if structured:
                    assert not reply.is_error, reply.content
                    assert isinstance(reply.structured_content, dict)
                    return reply.structured_content
                assert not reply.is_error and reply.structured_content["rejected"] in (0, 1)
                return reply.structured_content["rejected"]

            yield execute


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    start = monotonic()
    original = PersistentRTM.load(args.checkpoint, args.weights, scope="transport-336", warmup=False)
    learning = DirectionalMemory(relational=True).eval().requires_grad_(False)
    learning.load_state_dict(load_file(args.candidate), strict=True)
    earlier = RelationMemory().eval().requires_grad_(False)
    earlier.load_state_dict(load_file(args.previous), strict=True)
    counts = {"openapi": 0, "mcp": 0}
    with closing(policy_source()) as source, http_tool() as http, mcp_tool() as mcp:
        def physical(_db, kind, profile, malformed, _defaults, _effects, marker):
            assert profile in PROFILES
            prefix = "new-observation-" if marker.startswith("new-observation-") else "untouched-"
            world = int(marker.removeprefix(prefix).split("-", 1)[0])
            protocol = "openapi" if kind % 2 == 0 else "mcp"
            counts[protocol] += 1
            request = {"world": world, "kind": kind, "profile": profile, "malformed": malformed, "marker": marker}
            return (http if protocol == "openapi" else mcp)(request)

        rows = [evaluate(original, learning, earlier, source, world, split=SPLIT, execute_tool=physical) for world in range(24)]
    arms = {"directional": "trained", "previous_refit": "ablated", "original": "original", "pooled": "pooled_exact", "separate": "separate_exact"}
    reports = {name: {arm: mean(row["scores"][key] for row in cohort) for arm, key in arms.items()}
               for name, cohort in (("all", rows), ("shared", [row for row in rows if row["shared_policy"]]),
                                    ("different", [row for row in rows if not row["shared_policy"]]))}
    all_scores = reports["all"]
    passed = (all_scores["previous_refit"] - all_scores["directional"] >= .01
              and all(reports[key]["directional"] <= min(reports[key]["pooled"], reports[key]["separate"]) + .02 for key in ("shared", "different"))
              and min(counts.values()) >= 100)
    with args.candidate.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    print(json.dumps({"run": 336, "decision": "keep" if passed else "discard", "seconds": monotonic()-start,
                      "candidate_sha256": digest, "protocol_calls": counts, "reports": reports,
                      "heldout": sum(row["heldout"] for row in rows), "rows": rows, "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    stdio() if sys.argv[1:] == ["--stdio"] else main()
