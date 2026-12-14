"""Probe Unicode length policies over actual OpenAPI and MCP transports."""

import argparse
from contextlib import ExitStack, closing, contextmanager
from functools import partial
import json
import os
from pathlib import Path
import secrets
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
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
from rtm_schema_release import API, append, event, serve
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
GRID = tuple((prefix + "a"*size, limit)
             for limit in (5, 9)
             for prefix in ("", "é", "한", "😀", "e\u0301", "한", "e\u0301"*3)
             for size in range(9))
HELD = tuple(prefix + "b"*size for prefix in ("ß", "東京", "𐐷", "a\u0308", "가", "n\u0303"*2)
             for size in (2, 4, 6, 8))


def payload(text):
    return {"submission": {"text": text}}


class Submission(BaseModel):
    text: str | None = None


class TextPolicy:
    def __init__(self, mode, *, inclusive=True):
        self.mode, self.inclusive = mode, inclusive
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
            bound = "maximum" if self.inclusive else "exclusiveMaximum"
            return int(not Draft202012Validator({bound: 2*self.limit}).is_valid(len(text.encode("utf-16-le"))))
        if self.mode == "codepoint":
            maximum = self.limit - int(not self.inclusive)
            return int(not Draft202012Validator({"maxLength": maximum}).is_valid(text))
        with closing(sqlite3.connect(":memory:")) as database:
            database.create_function("nfc", 1, partial(normalize, "NFC"), deterministic=True)
            value = "nfc(value)" if self.mode == "normalized" else "value"
            comparison = "<=" if self.inclusive else "<"
            definition = ("CREATE TABLE intake(value TEXT NOT NULL, limit_n INTEGER, "
                          f"CHECK(length(CAST({value} AS BLOB)) {comparison} limit_n))")
            database.execute(definition)
            try:
                database.execute("INSERT INTO intake VALUES (?, ?)", (text, self.limit))
            except sqlite3.IntegrityError:
                return 1
        return 0


@contextmanager
def http_tool(mode, *, inclusive=True):
    policy = TextPolicy(mode, inclusive=inclusive)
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


def mcp_service(mode, *, inclusive=True):
    policy, server = TextPolicy(mode, inclusive=inclusive), MCPServer("Document intake preview")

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
def mcp_tool(mode, *, inclusive=True):
    args = [str(Path(__file__).resolve()), "--stdio", mode]
    if not inclusive:
        args.append("--exclusive")
    params = StdioServerParameters(command=sys.executable, args=args,
                                   env={"PYTHONPATH": os.environ["PYTHONPATH"], "PYTHONDONTWRITEBYTECODE": "1"})
    with TemporaryFile(mode="w+") as log, start_blocking_portal() as portal:
        client = Client(stdio_client(params, errlog=log))
        with portal.wrap_async_context_manager(client):
            tool = next(tool for tool in portal.call(client.list_tools).tools if tool.name == "preview")

            def call(tool_name, **kwargs):
                answer = portal.call(partial(client.call_tool, tool_name, arguments=kwargs))
                assert not answer.is_error, answer
                return answer.structured_content

            yield (ToolSchema.from_mcp(tool), lambda text: call("preview", **payload(text))["rejected"],
                   lambda limit, paused=False: call("configure", limit=limit, paused=paused),
                   lambda name: call("measure", name=name)["value"])


def open_tools(stack, *, inclusive=True):
    return {name: stack.enter_context(factory(name, inclusive=inclusive))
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


class ScopeTrial:
    def __init__(self, name, schema, *, rich):
        self.name, self.schema, self.rich = name, schema, rich
        self.route = f"{API}/{name}"
        self.revision = 0
        self.channels = []

    def declaration(self):
        option = {"text_length_paths": [TEXT_PATH]} if self.rich else {}
        return {"name": self.name, "schema": self.schema.document, "compound": False, "bounded_forecast": True,
                "instrumentation": CATALOG, **option,
                "points": [{"payload": payload(text), "context": {}} for text, _ in GRID]}

    def record(self, writer, kind, **details):
        identity = f"evidence-{self.revision}"
        self.revision = append(writer, self.name, event(self.schema, identity, self.revision, kind, **details))["revision"]
        return identity

    def plan(self, writer, route):
        status, reply = writer.request("GET", f"{self.route}/{route}")
        assert status == 200 and reply["revision"] == self.revision, reply
        return reply["plan"]

    def proposal(self, text, measure):
        inputs = {"payload": payload(text), "context": {}, "schema_sha256": self.schema.digest,
                  "measurements": {name: measure(name) for name in self.channels}}
        return f"{self.route}/forecast", inputs

    def answer(self, reader, request):
        status, result = reader.request("POST", *request)
        assert status == 200 and result["revision"] == self.revision, (self.name, result)
        return result


def exercise(reader, writer, pair, tool, held):
    _, invoke, configure, measure = tool
    assert reader.request("GET", f"{pair[0].route}/instrument-plan")[0] == 401

    def evidence(point, *, paused=False):
        text, capacity = GRID[point]
        assert configure(capacity, paused) == {"configured": True}
        return invoke(text)

    seeds = [GRID.index(("a"*amount, capacity)) for amount in (4, 7) for capacity in (5, 9)]
    for point in seeds:
        outcome = evidence(point)
        for scope in pair:
            scope.record(writer, "observe", point=point, rejected=outcome)
    measured = {}
    for scope in pair:
        assert scope.answer(reader, scope.proposal("bbbb", measure))["status"] == "abstained"
        for _ in CATALOG["channels"]:
            plan = scope.plan(writer, "instrument-plan")
            if plan is None:
                break
            channel = plan["instrument"]
            if channel not in measured:
                values = []
                for _, capacity in GRID:
                    assert configure(capacity) == {"configured": True}
                    values.append(measure(channel))
                measured[channel] = values
            scope.record(writer, "measure", instrument=channel, values=measured[channel], plan_sha256=plan["plan_sha256"])
            scope.channels.append(channel)
        assert "limit" in scope.channels, scope.name

    probes = dict.fromkeys((scope.name for scope in pair), 0)
    for _ in range(16):
        plans = {scope.name: scope.plan(writer, "probe") for scope in pair}
        tested = {point: evidence(point) for point in sorted({plan["point"] for plan in plans.values() if plan})}
        if not tested:
            break
        for scope in pair:
            plan = plans[scope.name]
            if plan is not None:
                point = plan["point"]
                scope.record(writer, "probe", point=point, rejected=tested[point], plan_sha256=plan["plan_sha256"])
                probes[scope.name] += 1
            for point, outcome in tested.items():
                if plan is None or point != plan["point"]:
                    scope.record(writer, "observe", point=point, rejected=outcome)

    assert configure(7) == {"configured": True}
    forecasts = {scope.name: [(request, scope.answer(reader, request)) for text in held
                              for request in [scope.proposal(text, measure)]] for scope in pair}
    actuals = [invoke(text) for text in held]
    summary = {}
    for scope in pair:
        probabilities = [result.get("probability") for _, result in forecasts[scope.name]]
        costs = [(0.5 if p is None else p) - outcome for p, outcome in zip(probabilities, actuals, strict=True)]
        summary[scope.name] = {"heldOut": len(held), "covered": sum(p is not None for p in probabilities),
                               "correct": sum(p is not None and int(p >= .5) == truth
                                              for p, truth in zip(probabilities, actuals, strict=True)),
                               "brier": sum(cost*cost for cost in costs)/len(costs), "approvedProbes": probes[scope.name],
                               "instruments": scope.channels}
    candidate = pair[0]
    request, before = next(row for row in forecasts[candidate.name] if row[1]["status"] == "predicted")
    contradiction = evidence(seeds[0], paused=True)
    assert contradiction == 1
    target = candidate.record(writer, "observe", point=seeds[0], rejected=contradiction)
    assert candidate.answer(reader, request)["status"] == "abstained"
    candidate.record(writer, "retract", target=target)
    assert candidate.answer(reader, request) == {**before, "revision": candidate.revision}
    repeated = [(scope, request, {**result, "revision": scope.revision}) for scope in pair
                for request, result in forecasts[scope.name]]
    return summary, repeated


def release(checkpoint, weights, *, holdouts=None):
    with ExitStack() as stack:
        root = Path(stack.enter_context(TemporaryDirectory(prefix="rtm-text-limits-")))
        tools = open_tools(stack)
        candidates = {name: (ScopeTrial(f"{name}-text", ToolSchema(tool[0].document, text_length_paths=[TEXT_PATH]), rich=True),
                             ScopeTrial(f"{name}-length", tool[0], rich=False)) for name, tool in tools.items()}
        manifest, database = root / "manifest.json", root / "journal.sqlite3"
        scopes = [scope for pair in candidates.values() for scope in pair]
        manifest.write_text(json.dumps({"scopes": [scope.declaration() for scope in scopes]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        config = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", manifest)
        results, replay = {}, []
        with serve(root, config, database, viewer, executor, startup_timeout=180) as (process, reader, writer):
            for name, pair in candidates.items():
                held = HELD if holdouts is None else holdouts[name]
                summary, receipts = exercise(reader, writer, pair, tools[name], held)
                results.update(summary)
                replay.extend(receipts)
            process.kill()
            assert process.wait(timeout=20) < 0
        with serve(root, config, database, viewer, executor, startup_timeout=180) as (_, reader, _):
            for scope, request, expected in replay:
                assert scope.answer(reader, request) == expected
        audit = json.loads(subprocess.check_output((sys.executable, "-m", "rtm_service", "audit-schema", "--db", database,
                                                   *config), timeout=180))
        assert audit == {scope.name: scope.revision for scope in scopes}
    good = all(results[f"{name}-text"]["correct"] >= 12 and results[f"{name}-text"]["approvedProbes"] > 0
               and results[f"{name}-text"]["covered"] == results[f"{name}-text"]["correct"] for name in NAMES)
    gain = sum(results[f"{name}-length"]["brier"] - results[f"{name}-text"]["brier"] for name in NAMES)/len(NAMES)
    accepted = good and gain > 0 and results["codepoint-text"]["brier"] <= results["codepoint-length"]["brier"] + 1e-12
    return {"run": 411, "accepted": accepted, "scopes": results, "balancedBrierGain": gain,
            "withdrawalRestored": True, "restartReplayed": len(replay), "ledgerAudit": audit, "approvedCustomerCases": 0}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        mcp_service(sys.argv[2], inclusive=sys.argv[3:] != ["--exclusive"])
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--checkpoint", type=Path)
        parser.add_argument("--weights", type=Path)
        args = parser.parse_args()
        if (args.checkpoint is None) != (args.weights is None):
            parser.error("--checkpoint and --weights must be supplied together")
        result = release(args.checkpoint, args.weights) if args.checkpoint else reproduce()
        print(json.dumps(result, indent=2))
