"""Run revision-bound learned reads against real OpenAPI and MCP tools."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from copy import deepcopy
from functools import partial
from functools import partial
from itertools import product
import json
import os
from pathlib import Path
from math import ceil
import secrets
import signal
import sqlite3
from statistics import mean
from subprocess import run
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Barrier, Thread
from time import monotonic, sleep

from anyio.from_thread import start_blocking_portal
from mcp import Client as MCPClient, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel
from werkzeug.serving import make_server
from werkzeug.wrappers import Request, Response

from rtm_model.tool_schema import ToolSchema
from rtm_service.ledger import Ledger
from rtm_schema_release import API, append, event, serve
from test_rtm_service import Client
from tool_transports import QuietHandler


class Batch(BaseModel):
    profile: str
    kind: int
    bad: int
    override: int
    batch: int


TOOL = "/preview"
OPENAPI = {"openapi": "3.1.2", "info": {"title": "Hidden-policy preview", "version": "1"},
           "paths": {TOOL: {"post": {"requestBody": {"content": {"application/json": {
               "schema": Batch.model_json_schema()}}}, "responses": {"200": {"description": "Preview result"}}}}}}


def read_channel(database, name):
    column = {"policy": "strict", "layout": "theme"}[name]
    with closing(sqlite3.connect(database)) as db:
        return dict(db.execute(f"SELECT name, {column} FROM profile"))


def evaluate(database, row):
    with closing(sqlite3.connect(database)) as db:
        rejected, = db.execute("SELECT strict AND ? AND NOT ? FROM profile WHERE name=?",
                               (row["bad"], row["override"], row["profile"])).fetchone()
    return {"rejected": rejected}


@contextmanager
def http_tool(database, *, preview=evaluate):
    schema = ToolSchema.from_openapi(OPENAPI, TOOL, "post")

    @Request.application
    def app(request):
        if request.method == "GET" and request.path == "/openapi.json":
            return Response(json.dumps(OPENAPI), content_type="application/json")
        if request.method == "GET" and request.path == "/channel":
            value = read_channel(database, request.args["name"])
        elif request.method == "POST" and request.path == TOOL and schema.validator.is_valid(request.get_json()):
            value = preview(database, request.get_json())
        else:
            return Response(status=404)
        return Response(json.dumps(value), content_type="application/json")

    with make_server("127.0.0.1", 0, app, request_handler=QuietHandler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        client = Client(server.server_port, "")

        def fetch(method, path, body=None):
            status, data = client.request(method, path, body, auth=False)
            assert status == 200, (status, data)
            return data

        try:
            published = fetch("GET", "/openapi.json")
            yield (ToolSchema.from_openapi(published, TOOL, "post"),
                   lambda row: fetch("POST", TOOL, row)["rejected"],
                   lambda name: fetch("GET", f"/channel?name={name}"), ())
        finally:
            server.shutdown()
            worker.join()


def serve_mcp(database, *, execute=evaluate):
    app = MCPServer("Read-only validation preview")

    @app.tool()
    def preview(batch: Batch) -> dict[str, int]:
        return execute(database, batch.model_dump())

    @app.tool()
    def read_setting(name: str) -> dict[str, int]:
        return read_channel(database, name)

    app.run(transport="stdio")


@contextmanager
def mcp_tool(database, *, entrypoint=__file__):
    params = StdioServerParameters(command=sys.executable, args=[entrypoint, "--stdio", str(database)],
                                   env={"PYTHONPATH": os.environ["PYTHONPATH"], "PYTHONDONTWRITEBYTECODE": "1"})
    with TemporaryFile(mode="w+") as log, start_blocking_portal() as portal:
        client = MCPClient(stdio_client(params, errlog=log))
        with portal.wrap_async_context_manager(client):
            tools = {tool.name: tool for tool in portal.call(client.list_tools).tools}

            def fetch(name, arguments):
                reply = portal.call(partial(client.call_tool, name, arguments=arguments))
                assert not reply.is_error, reply
                return reply.structured_content

            yield (ToolSchema.from_mcp(tools["preview"]), lambda row: fetch("preview", row)["rejected"],
                   lambda name: fetch("read_setting", {"name": name}), ("batch",))


def declaration(name, source, capability, *, hypothesis=False, automatic=False, expected_role="policy"):
    schema, _, _, path = source
    rows = [dict(profile=p, bad=b, override=o, batch=z, kind=capability)
            for p, b, o, z in product(("idle", "work"), range(2), range(2), range(4))]
    payloads = rows if not path else [{"batch": row} for row in rows]
    request = ["value", "request", *path]
    scope = {"name": name, "schema": schema.document, "compound": True,
             "instrumentation": {"purpose": "Predict whether live strict validation rejects an input batch.",
                                 "channels": {"policy": "Read the live strict validation policy for each profile.",
                                              "layout": "Read the unrelated display theme number for each profile."}},
             "points": [{"payload": row, "context": {}} for row in payloads],
             "relation_projection": {"capability": [*request, "kind"], "input": [*request, "bad"],
                                     "contexts": [["instrument", "*" if automatic else "policy"], [*request, "override"]]}}
    if hypothesis:
        scope["hypothesis_prior"] = {"one-context": 0.1642387523747172, "conjunction": 0.6664069701177641,
                                     "exclusive": 0.16935427750751877}
    if expected_role == "layout":
        channels = scope["instrumentation"]["channels"]
        channels["policy"], channels["layout"] = channels["layout"], channels["policy"]
    return scope, rows, payloads


def observe(read, write, name, transport, rows, payloads, *, independent=True, hypothesis=False, raw_binding=False,
            paired=None, automatic=False, expected_role="policy"):
    schema, execute, measure, _ = transport
    measurements = {}
    revision = 0
    used = set()
    interventions = []
    evidence_sources = []
    first_read_ms = None
    candidate = "hypothesis-forecast" if hypothesis else "relation-forecast"

    def fetch(method, action, body=None, client=write):
        return client.request(method, f"{API}/{name}/{action}", body)

    def query(point, values):
        return {"payload": payloads[point], "context": {}, "schema_sha256": schema.digest,
                "measurements": values}

    def forecast(point, action=candidate, *, missing=False):
        nonlocal first_read_ms
        values = {} if missing else {key: channel[point] for key, channel in measurements.items()}
        began = monotonic()
        status, reply = fetch("POST", action, query(point, values), read if action == "forecast" else write)
        assert status == 200, (status, reply)
        if action == candidate and first_read_ms is None and "probability" in reply:
            first_read_ms = (monotonic() - began) * 1000
        return reply

    def append_event(identity, kind, *, source="intervention-worker", **data):
        nonlocal revision
        base = event(schema, identity, revision, kind, **data)
        receipt = {**base, "source": source if independent else "one-provider"}
        revision = append(write, name, receipt)["revision"]
        return receipt

    def plan(kind):
        status, answer = fetch("GET", kind)
        assert status == 200 and answer["revision"] == revision, (status, answer, revision)
        return answer["plan"]

    assert fetch("POST", candidate, query(0, {}), read)[0] == 401
    assert forecast(0) == {"status": "abstained", "revision": 0}
    for point, row in enumerate(rows):
        if row["bad"] and not row["override"] and not row["batch"]:
            receipt = append_event(f"seed-{point}", "observe", source=f"bootstrap-{row['profile']}",
                                   point=point, rejected=execute(payloads[point]))
            evidence_sources.append(receipt["source"])
            used.add(point)
    assert forecast(0) == {"status": "abstained", "revision": revision}
    while current := plan("instrument-plan"):
        channel = current["instrument"]
        readings = measure(channel)
        values = [readings[row["profile"]] for row in rows]
        append_event(f"read-{channel}", "measure", source="settings-reader",
                     instrument=channel, values=values, plan_sha256=current["plan_sha256"])
        measurements[channel] = values
    assert "policy" in measurements
    assert forecast(0) == {"status": "abstained", "revision": revision}
    while current := plan("probe"):
        point = current["point"]
        assert point not in used and all(values[point] == values[current["anchor"]] for values in measurements.values())
        actual = execute(payloads[point])
        assert fetch("POST", "events", event(schema, "bad-ticket", revision, "probe", point=point, rejected=actual,
                                              plan_sha256="bad-ticket"))[0] == 409
        receipt = append_event(f"probe-{len(interventions)}", "probe", point=point, rejected=actual,
                               plan_sha256=current["plan_sha256"])
        interventions.append(receipt)
        evidence_sources.append(receipt["source"])
        used.add(point)
    assert interventions
    role_observations = 0
    if automatic and independent:
        def matching_request(first, second):
            return all(first[key] == second[key] for key in first if key != "profile")

        for record in interventions:
            point = record["point"]
            options = [i for i, row in enumerate(rows) if i not in used and matching_request(rows[point], row)
                       and sum(values[point] != values[i] for values in measurements.values()) == 1]
            for i in options:
                source = f"independent-role-observation-{i}"
                append_event(f"role-{i}", "observe", source=source, point=i, rejected=execute(payloads[i]))
                used.add(i)
                role_observations += 1
    held = sorted(set(range(len(rows))) - used)
    controls = {i: forecast(i, "forecast") for i in held} if independent else {}
    if paired is not None and independent:
        # Warm calibration from already executed requests before timing prospective pairs.
        for point in sorted(used):
            assert forecast(point)["status"] == "certified"
        saved = {}
        for i in held:
            values = {key: channel[i] for key, channel in measurements.items()}
            saved[i] = paired.score(name, i, query(i, values), controls[i], lambda: forecast(i))
    else:
        saved = {i: forecast(i) for i in held}
    if not independent:
        assert all(row["status"] == "abstained" for row in saved.values())
        return {"duplicateSourceAbstentions": len(held), "revision": revision}, {}
    if name.startswith("correlated"):
        assert not role_observations and all(row["status"] == "abstained" for row in saved.values())
        return {"confoundedAbstentions": len(held), "revision": revision}, {}
    assert all(row["status"] == ("tentative" if hypothesis else "predicted") for row in saved.values()), (name, used, saved)
    if automatic:
        assert role_observations and all(row["instrument"] == expected_role for row in saved.values())
        append_event("withdraw-role-channel", "unmeasure", instrument="layout")
        values = measurements.pop("layout")
        assert all(forecast(i)["status"] == "abstained" for i in held)
        ticket = plan("instrument-plan")
        assert ticket["instrument"] == "layout"
        checked = measure("layout")
        assert values == [checked[row["profile"]] for row in rows]
        append_event("reacquire-role-channel", "measure", instrument="layout", values=values, plan_sha256=ticket["plan_sha256"])
        measurements["layout"] = values
        saved = {i: {**result, "revision": revision} for i, result in saved.items()}
        assert {i: forecast(i) for i in held} == saved
    certified = 0
    if hypothesis:
        certified = sum(forecast(i)["status"] == "certified" for i in used)
        assert certified == len(used), (name, used, certified)
    aliases = 0
    if raw_binding:
        for i in used:
            message = query(i, {key: channel[i] for key, channel in measurements.items()})
            message["payload"] = deepcopy(message["payload"])
            raw = message["payload"]
            raw = raw["batch"] if isinstance(raw["batch"], dict) else raw
            raw["profile"] = "twin"
            assert fetch("POST", candidate, message) == (200, {"status": "abstained", "revision": revision})
            aliases += 1
    assert all(forecast(i, missing=True)["status"] == "abstained" for i in held)
    actual = {i: execute(payloads[i]) for i in held}
    if paired is not None:
        for i, outcome in actual.items():
            paired.observe(name, i, outcome)
    assert set(actual.values()) == {0, 1}
    victim = interventions[-1]
    before = saved[held[0]]
    append_event("wrong-revision", "correct", source="reviewer", target=victim["event_id"], rejected=1 - victim["rejected"])
    changed = {i: forecast(i) for i in held}
    assert changed[held[0]].get("probability") != before["probability"] or any(
        row.get("probability") != saved[i]["probability"] for i, row in changed.items())
    fresh = execute(payloads[victim["point"]])
    assert fresh == victim["rejected"]
    append_event("confirmed-correction", "correct", source="reviewer", target=victim["event_id"], rejected=fresh)
    expected = {i: {**row, "revision": revision} for i, row in saved.items()}
    assert {i: forecast(i) for i in held} == expected
    result = {"revision": revision, "readChannels": list(measurements), "interventions": len(interventions),
              "sources": len(set(evidence_sources)), "held": len(held), "positives": sum(actual.values()),
              "changed": sum(changed[i].get("probability") != saved[i]["probability"] for i in held),
              "learnedBrier": mean((saved[i]["probability"] - actual[i]) ** 2 for i in held),
              "structuralBrier": mean((controls[i]["probability"] - actual[i]) ** 2 for i in held),
              "learnedWrong": sum(int(saved[i]["probability"] >= .5) != actual[i] for i in held)}
    if hypothesis:
        result["certifiedObservedPoints"] = certified
        result["tentativeUnexecutedPoints"] = len(held)
        result["firstHypothesisMs"] = first_read_ms
    if raw_binding:
        result["unapprovedAliasesAbstained"] = aliases
    if automatic:
        result["selectedInstrument"] = saved[held[0]]["instrument"]
        result["roleObservations"] = role_observations
        result["roleReacquisitionExact"] = True
    bodies = {i: query(i, {key: channel[i] for key, channel in measurements.items()}) for i in held}
    return result, {i: (bodies[i], row) for i, row in expected.items()}


def sustained(client, database, cases, tools, forecasts, candidate, duration):
    focus = "openapi"
    receipts = Ledger(database).history(focus, 0, 100)
    intervention = next(row["event"] for row in reversed(receipts) if row["event"]["type"] == "probe")
    known = forecasts[focus]
    revision = next(iter(known.values()))[1]["revision"]
    transport, _, _ = cases[focus]
    tool = tools[focus]
    actual = tool[1](transport["points"][intervention["point"]]["payload"])
    assert actual == intervention["rejected"]
    probes = {name: list(values.items())[:4] for name, values in forecasts.items() if values}
    expected = {(name, reply["revision"], index): reply
                for name, requests in probes.items() for index, (_, reply) in requests}
    requests = [(name, index, query) for name, rows in probes.items() for index, (query, _) in rows]
    barrier = Barrier(5, timeout=30)
    ends = monotonic() + duration

    def reader(offset):
        checks = []
        barrier.wait()
        while monotonic() < ends:
            name, index, query = requests[(offset + len(checks)) % len(requests)]
            started = monotonic()
            status, result = client.request("POST", f"{API}/{name}/{candidate}", query)
            assert status == 200, (status, result)
            checks.append((name, index, result, (monotonic() - started) * 1000))
        return checks

    def amend(rev, cycle, rejected):
        receipt = event(tools[focus][0], f"soak-{cycle}", rev, "correct", source="reviewer",
                        target=intervention["event_id"], rejected=rejected)
        new = append(client, focus, receipt)["revision"]
        for index, (query, _) in probes[focus]:
            status, response = client.request("POST", f"{API}/{focus}/{candidate}", query)
            assert status == 200 and response["revision"] == new
            expected[(focus, new, index)] = response
        return new

    cycle = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        running = [pool.submit(reader, i) for i in range(4)]
        barrier.wait()
        while monotonic() < ends - 2:
            revision = amend(revision, cycle, (1 - actual) if cycle % 2 == 0 else actual)
            cycle += 1
            sleep(min(4, max(0, ends - monotonic())))
        if cycle % 2:
            revision = amend(revision, cycle, actual)
            cycle += 1
        readings = [row for worker in running for row in worker.result(timeout=20)]
    assert cycle > 1 and readings
    for name, index, result, _ in readings:
        assert result == expected[(name, result["revision"], index)]
    forecasts[focus] = {index: (query, {**reply, "revision": revision}) for index, (query, reply) in known.items()}
    by_scope = {}
    for name in probes:
        values = sorted(latency for scope, _, _, latency in readings if scope == name)
        by_scope[name] = {"requests": len(values), "p95Ms": values[ceil(.95 * len(values)) - 1],
                          "p99Ms": values[ceil(.99 * len(values)) - 1]}
    assert all(scope["p95Ms"] <= 50 for scope in by_scope.values()), by_scope
    return {"seconds": duration, "scopes": by_scope, "corrections": cycle, "mismatches": 0, "finalRevision": revision}


def release(checkpoint, weights, *, hypothesis=False, parallel=False, soak=0, raw_binding=False,
            capture_release=None, startup_calibration=False, automatic=False, swapped_names=False):
    with TemporaryDirectory(prefix="rtm-relation-341-") as tmp:
        root = Path(tmp)
        policy = root / "policy.sqlite3"
        with closing(sqlite3.connect(policy)) as db, db:
            db.execute("CREATE TABLE profile(name TEXT PRIMARY KEY, strict INTEGER, theme INTEGER)")
            db.executemany("INSERT INTO profile VALUES (?, ?, ?)", [("idle", 0, 7), ("work", 1, 7)])
        started = monotonic()
        with ExitStack() as stack:
            http, mcp = stack.enter_context(http_tool(policy)), stack.enter_context(mcp_tool(policy))
            tools = {"openapi": http, "mcp": mcp, "same-source": http}
            if automatic:
                correlated = root / "correlated.sqlite3"
                with closing(sqlite3.connect(correlated)) as db, db:
                    db.execute("CREATE TABLE profile(name TEXT PRIMARY KEY, strict INTEGER, theme INTEGER)")
                    db.executemany("INSERT INTO profile VALUES (?, ?, ?)", [("idle", 0, 0), ("work", 1, 1)])
                tools["correlated-http"] = stack.enter_context(http_tool(correlated))
                tools["correlated-mcp"] = stack.enter_context(mcp_tool(correlated))
            expected_roles = dict.fromkeys(tools, "policy")
            if swapped_names:
                for name in ("mcp", "correlated-mcp"):
                    schema, execute, acquire, nested = tools[name]
                    tools[name] = (schema, execute, partial(renamed_instrument, acquire), nested)
                    expected_roles[name] = "layout"
            cases = {name: declaration(name, source, index % 2, hypothesis=hypothesis, automatic=automatic,
                                       expected_role=expected_roles[name])
                     for index, (name, source) in enumerate(tools.items())}
            manifest = root / "scopes.json"
            manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
            viewer, executor = secrets.token_hex(32), secrets.token_hex(32)
            for name, key in (("viewer", viewer), ("executor", executor)):
                target = root / name
                target.write_text(key)
                target.chmod(0o600)
            database, backup = root / "ledger.sqlite3", root / "restore.sqlite3"
            common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
            candidate = "hypothesis-forecast" if hypothesis else "relation-forecast"
            paired = None
            if capture_release is not None:
                from rtm_hypothesis_shadow_capture import PairedFixture

                paired = PairedFixture(root, ["openapi", "mcp"], capture_release)

            def client_factory(port, token, timeout):
                return Client(port, token, timeout=90 if paired is not None else timeout)

            def inspect(client, forecasts):
                for name, cases in forecasts.items():
                    for query, expected in cases.values():
                        assert client.request("POST", f"{API}/{name}/{candidate}", query) == (200, expected)

            def concurrent_reads(client, forecasts):
                checks = [(name, query, expected) for name, scoped in forecasts.items()
                          for query, expected in scoped.values()]

                def measure(entry):
                    name, query, expected = entry
                    began = monotonic()
                    actual = client.request("POST", f"{API}/{name}/{candidate}", query)
                    assert actual == (200, expected)
                    return (monotonic() - began) * 1000

                with ThreadPoolExecutor(max_workers=8) as pool:
                    latencies = sorted(pool.map(measure, checks * 4))
                return {"requests": len(latencies), "workers": 8, "mismatches": 0,
                        "p95Ms": latencies[ceil(.95 * len(latencies)) - 1]}

            startup = {}
            began = monotonic()
            with serve(root, common, database, viewer, executor, client_factory=client_factory,
                       startup_timeout=120) as (process, read, write):
                startup["fresh"] = monotonic() - began
                results, forecasts = {}, {}
                for name, (_, rows, payloads) in cases.items():
                    results[name], forecasts[name] = observe(read, write, name, tools[name], rows, payloads,
                                                            independent=name != "same-source", hypothesis=hypothesis,
                                                            raw_binding=raw_binding, paired=paired, automatic=automatic,
                                                            expected_role=expected_roles[name])
                inspect(write, forecasts)
                traffic = concurrent_reads(write, forecasts) if parallel else None
                if soak:
                    traffic = sustained(write, database, cases, tools, forecasts, candidate, soak)
                    results["openapi"]["revision"] = traffic["finalRevision"]
                    inspect(write, forecasts)
                command = [sys.executable, "-m", "rtm_service", "backup", "--db", str(database), "--output", str(backup)]
                run(command, check=True, capture_output=True, timeout=30)
                process.kill()
                assert process.wait(timeout=15) == -signal.SIGKILL
            audits = {}
            for label, source in (("active", database), ("backup", backup)):
                began = monotonic()
                with serve(root, common, source, viewer, executor, client_factory=client_factory,
                           startup_timeout=120) as (_, _, write):
                    startup[label] = monotonic() - began
                    inspect(write, forecasts)
                command = [sys.executable, "-m", "rtm_service", "audit-schema", *common, "--db", str(source)]
                audits[label] = json.loads(run(command, check=True, capture_output=True, timeout=60).stdout)
                assert audits[label] == {name: result["revision"] for name, result in results.items()}
            if startup_calibration:
                runtime_log = (root / "server.log").read_text()
                assert runtime_log.count("Hypothesis decoder calibration: computed") == 1
                assert runtime_log.count("Hypothesis decoder calibration: restored") == 2
                assert all(results[name]["firstHypothesisMs"] <= 10_000 for name in ("openapi", "mcp"))
        return {"run": 359 if swapped_names and startup_calibration else 358 if swapped_names
                else 357 if automatic else 355 if startup_calibration
                else 354 if raw_binding and soak == 900
                else 353 if paired else 352 if raw_binding else 351 if soak
                else 350 if parallel else 349 if hypothesis else 341,
                "scopes": results, "audit": audits,
                "killRecoveryExact": True, "backupRecoveryExact": True,
                "traffic": traffic, "fieldFixture": paired.report() if paired else None,
                "startupCalibration": startup if startup_calibration else None,
                "seconds": monotonic() - started, "approvedCustomerCases": 0}


def renamed_instrument(acquire, name):
    return acquire({"policy": "layout", "layout": "policy"}[name])


if __name__ == "__main__":
    if "--stdio" in sys.argv:
        serve_mcp(Path(sys.argv[2]))
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--checkpoint", type=Path, required=True)
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--hypothesis", action="store_true")
        parser.add_argument("--parallel", action="store_true")
        parser.add_argument("--soak", default=0, type=int)
        parser.add_argument("--raw-binding", action="store_true")
        parser.add_argument("--capture-release")
        parser.add_argument("--startup-calibration", action="store_true")
        parser.add_argument("--automatic", action="store_true")
        parser.add_argument("--swapped-names", action="store_true")
        args = parser.parse_args()
        print(json.dumps(release(args.checkpoint, args.weights, hypothesis=args.hypothesis, parallel=args.parallel,
                                 soak=args.soak, raw_binding=args.raw_binding, capture_release=args.capture_release,
                                 startup_calibration=args.startup_calibration, automatic=args.automatic,
                                 swapped_names=args.swapped_names),
                         indent=2))
