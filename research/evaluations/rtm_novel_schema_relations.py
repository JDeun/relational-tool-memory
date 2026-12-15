"""Forecast new OpenAPI and MCP requests with a matched-evidence rule control."""

import argparse
import json
import os
import secrets
import sqlite3
import subprocess
import sys
from contextlib import ExitStack, closing, contextmanager
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Thread

from anyio.from_thread import start_blocking_portal
from jsonschema import Draft202012Validator
from mcp import Client as MCPClient
from mcp import StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel
from rtm_schema_dual_instruments import ScopeTrial
from rtm_schema_release import serve
from rtm_unlogged_conditions import brier
from test_rtm_service import Client
from tool_transports import QuietHandler
from werkzeug.serving import make_server
from werkzeug.wrappers import Request, Response

from rtm_model.memory import CAPABILITIES
from rtm_model.tool_schema import ToolSchema

PROFILES = ("dé-p", "서구-봄", "nord", "南区-秋")
POLICIES = {"openapi": (6, 9, 2, 13, 5, 10), "mcp": (9, 6, 13, 2, 10, 5)}
HELD_POLICIES = {"openapi": (4, 11, 1, 14, 3, 12), "mcp": (11, 4, 14, 1, 12, 3)}
CHANNELS = {"openapi": ("ledger_tier", "warehouse_flag"), "mcp": ("service_band", "route_grade")}
PRIOR = {"one-context": .25, "conjunction": .50, "exclusive": .25}
BOOTSTRAP = (0, 12, 24, 36, 6, 19)
HELD_BOOTSTRAP = ((0, 12, 24, 36, 6, 31),) * 2 + (BOOTSTRAP,) * 2 + ((0, 12, 24, 36, 6, 31),) * 2
PROBE_BUDGET = 2
PATH = "/simulation/manifest"


class LineItem(BaseModel):
    workflow: int
    extended: int
    family: int


class Manifest(BaseModel):
    site: str
    trace: str
    line: LineItem


class Selector(BaseModel):
    mode: int
    flagged: int
    family: int


class Delivery(BaseModel):
    district: str
    stamp: str
    selector: Selector


OPENAPI = {"openapi": "3.1.0", "info": {"title": "Manifest simulation", "version": "1"}, "paths": {PATH: {"post": {
    "requestBody": {"content": {"application/json": {"schema": Manifest.model_json_schema()}}},
    "responses": {"200": {"description": "Outcome"}},
}}}}


def setup(path, policies):
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE policy(protocol, workflow, site, first, second, capacity)")
        db.executemany("INSERT INTO policy VALUES (?, ?, ?, ?, ?, ?)",
                       [(protocol, workflow, site, index // 2, index % 2, 1 if mask & (1 << index) else 3)
                        for protocol, masks in policies.items() for workflow, mask in enumerate(masks)
                        for index, site in enumerate(PROFILES)])
        db.commit()


def measurements(path, protocol, workflow, channel):
    axis = CHANNELS[protocol].index(channel)
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("SELECT site, first, second FROM policy WHERE protocol=? AND workflow=?",
                          (protocol, workflow)).fetchall()
    return {row[0]: row[1 + axis] for row in rows}


def capacity(db, protocol, workflow, site):
    (limit,) = db.execute("SELECT capacity FROM policy WHERE protocol=? AND workflow=? AND site=?",
                          (protocol, workflow, site)).fetchone()
    return limit


@contextmanager
def openapi_tool(path):
    @Request.application
    def endpoint(request):
        if request.method == "GET" and request.path == "/openapi.json":
            value = OPENAPI
        elif request.method == "GET" and request.path == "/measure":
            value = measurements(path, "openapi", int(request.args["mode"]), request.args["channel"])
        elif request.method == "POST" and request.path == PATH:
            body = Manifest.model_validate(request.get_json())
            with closing(sqlite3.connect(path)) as db:
                limit = capacity(db, "openapi", body.line.workflow, body.site)
            rule = Draft202012Validator({"type": "array", "maxItems": limit})
            value = {"rejected": int(not rule.is_valid([0] * (1 + body.line.extended)))}
        else:
            return Response(status=404)
        return Response(json.dumps(value), content_type="application/json")

    with make_server("127.0.0.1", 0, endpoint, request_handler=QuietHandler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        client = Client(server.server_port, "")

        def call(method, route, payload=None):
            status, value = client.request(method, route, payload, auth=False)
            assert status == 200, value
            return value

        try:
            yield (ToolSchema.from_openapi(call("GET", "/openapi.json"), PATH, "post"),
                   lambda payload: call("POST", PATH, payload)["rejected"],
                   lambda mode, channel: call("GET", f"/measure?mode={mode}&channel={channel}"),
                   CHANNELS["openapi"], ())
        finally:
            server.shutdown()
            worker.join()


def mcp_serve(path):
    server = MCPServer("Delivery policy preview")

    @server.tool()
    def stage(order: Delivery) -> dict[str, int]:
        with closing(sqlite3.connect(path)) as policy, closing(sqlite3.connect(":memory:")) as preview:
            limit = capacity(policy, "mcp", order.selector.mode, order.district)
            preview.execute("CREATE TABLE delivery(remaining INTEGER CHECK(remaining >= 0))")
            try:
                preview.execute("INSERT INTO delivery VALUES (?)", (limit - 1 - order.selector.flagged,))
            except sqlite3.IntegrityError:
                return {"rejected": 1}
        return {"rejected": 0}

    @server.tool()
    def measure(mode: int, channel: str) -> dict[str, int]:
        return measurements(path, "mcp", mode, channel)

    server.run(transport="stdio")


@contextmanager
def mcp_tool(path):
    params = StdioServerParameters(command=sys.executable, args=[__file__, "--stdio", str(path)],
                                   env={"PYTHONPATH": os.environ["PYTHONPATH"], "PYTHONDONTWRITEBYTECODE": "1"})
    with TemporaryFile(mode="w+") as log, start_blocking_portal() as portal:
        client = MCPClient(stdio_client(params, errlog=log))
        with portal.wrap_async_context_manager(client):
            schema = next(tool for tool in portal.call(client.list_tools).tools if tool.name == "stage")

            def call(tool, args):
                reply = portal.call(client.call_tool, tool, args)
                assert not reply.is_error, reply
                return reply.structured_content

            yield (ToolSchema.from_mcp(schema), lambda payload: call("stage", payload)["rejected"],
                   lambda mode, channel: call("measure", {"mode": mode, "channel": channel}), CHANNELS["mcp"], ("order",))


def declaration(protocol, workflow, transport):
    schema, _, _, channels, _ = transport
    rows = [{"profile": profile, "bad": bad, "batch": batch, "kind": workflow}
            for profile, bad, batch in product(PROFILES, range(2), range(6))]
    family = workflow % CAPABILITIES
    if protocol == "openapi":
        payloads = [{"site": r["profile"], "trace": f"ms-{r['batch']}",
                     "line": {"workflow": workflow, "extended": r["bad"], "family": family}} for r in rows]
        capability, state = ("line", "family"), ("line", "extended")
    else:
        payloads = [{"order": {"district": r["profile"], "stamp": f"dl-{r['batch']}",
                              "selector": {"mode": workflow, "flagged": r["bad"], "family": family}}} for r in rows]
        capability, state = ("order", "selector", "family"), ("order", "selector", "flagged")
    case = {"name": f"{protocol}-{workflow}", "schema": schema.document, "compound": True,
            "points": [{"payload": p, "context": {}} for p in payloads],
            "instrumentation": {"purpose": "Check the approved region's current staging configuration.",
                                "channels": {key: f"Return {key} for approved staging." for key in channels}},
            "relation_projection": {"capability": ["value", "request", *capability],
                                    "input": ["value", "request", *state], "contexts": [["instrument", "*"]] * 2},
            "hypothesis_prior": PRIOR}
    return case, rows, payloads


def intervene(arm, bootstrap):
    for index in bootstrap:
        arm.observe(index)
    arm.acquire()
    confirmations = []
    for _ in range(PROBE_BUDGET):
        ticket = arm.ticket("probe")
        if ticket is None:
            break
        index = ticket["point"]
        assert arm.rows[index]["batch"] < 3
        instruments = ticket.get("confirm_instruments", [])
        if instruments:
            anchor = ticket["anchor"]
            assert ticket["discriminating"] is False and anchor in arm.touched
            assert arm.rows[anchor]["bad"] != arm.rows[index]["bad"]
            assert all(values[anchor] == values[index] for values in arm.measured.values())
            assert set(instruments) <= arm.measured.keys()
        receipt = arm.record(f"intervention-{index}", "probe", point=index, rejected=arm.execute_point(index),
                             plan_sha256=ticket["plan_sha256"])
        arm.probes.append(receipt)
        if instruments:
            confirmations.append((instruments, receipt))
        arm.touched.add(index)
        for other, row in enumerate(arm.rows):
            if (all(row[key] == arm.rows[index][key] for key in ("kind", "bad", "batch")) and
                    sum(values[other] != values[index] for values in arm.measured.values()) == 1):
                arm.observe(other)
    assert len(arm.touched) <= len(bootstrap) + 3 * PROBE_BUDGET
    assert arm.touched == arm.actuals.keys()
    return confirmations


def reference(arm, indices):
    def descriptor(index):
        return (*[arm.measured[ch][index] for ch in sorted(arm.measured)], arm.rows[index]["bad"])

    def rule(mask, cell):
        a, b, bad = cell
        return bad * ((mask >> (2 * a + b)) & 1)

    evidence = [(descriptor(index), arm.actuals[index]) for index in sorted(arm.touched)]
    compatible = []
    if len(arm.measured) == 2:
        compatible = [mask for mask in range(16) if all(rule(mask, cell) == observed for cell, observed in evidence)]
    rules, frequency = [], []
    for index in indices:
        cell = descriptor(index)
        matched = [observed for old, observed in evidence if old == cell]
        frequency.append(mean(matched) if len(arm.measured) == 2 and matched else None)
        rules.append(mean(rule(mask, cell) for mask in compatible) if compatible else None)
    return rules, frequency, len(compatible), len({descriptor(index) for index in indices})


def collect(arm, candidate, bootstrap):
    assert arm.predict(6)["status"] == "abstained"
    confirmations = intervene(arm, bootstrap)
    held = [index for index, row in enumerate(arm.rows) if row["batch"] >= 3]
    assert arm.touched.isdisjoint(held) and len(held) == 24
    learned = [arm.predict(index) for index in held]
    structure = [arm.predict(index, "forecast") for index in held]
    rule, frequency, survivors, cells = reference(arm, held)
    assert all(reply["revision"] == arm.revision for reply in (*learned, *structure))
    arms = {"learned": [x.get("probability") for x in learned], "structure": [x.get("probability") for x in structure],
            "uniformRules": rule, "cellFrequency": frequency}
    registered = sha256(json.dumps([arm.schema.digest, arm.revision, held, arms], sort_keys=True).encode()).hexdigest()
    labels = [arm.execute_point(index) for index in held]
    assert arm.revision == learned[0]["revision"]
    paired = {name: {**brier(scores, labels), "wrong": sum(p is not None and (p >= .5) != label
               for p, label in zip(scores, labels, strict=True))} for name, scores in arms.items()}
    additional = sum(p is not None and q is None and (p >= .5) == label
                     for p, q, label in zip(arms["learned"], arms["structure"], labels, strict=True))
    cases = [{"index": i, "label": y, **{name: scores[offset] for name, scores in arms.items()}}
             for offset, (i, y) in enumerate(zip(held, labels, strict=True))]
    report = {"policy": arm.kind, "forecastCommitment": registered, "evidenceExecutions": len(arm.touched),
              "interventions": len(arm.probes), "measured": sorted(arm.measured), "ruleSurvivors": survivors,
              "heldDescriptorCount": cells, "additionalCorrect": additional, "scores": paired, "pairs": cases}
    if candidate:
        restored = False
        if confirmations:
            _, receipt = confirmations[-1]
            original = receipt["rejected"]
            arm.record("misreported-confirmation", "correct", target=receipt["event_id"], rejected=1 - original)
            assert all(arm.predict(index)["status"] == "abstained" for index in held)
            checked = arm.execute_point(receipt["point"])
            assert checked == original
            arm.record("rechecked-confirmation", "correct", target=receipt["event_id"], rejected=checked)
            assert all(arm.predict(index) == {**reply, "revision": arm.revision}
                       for index, reply in zip(held, learned, strict=True))
            restored = True
        report.update(confirmations=[names for names, _ in confirmations], confirmationRestored=restored)
    return report, {index: {**reply, "revision": arm.revision} for index, reply in zip(held, learned, strict=True)}


def run(checkpoint, weights, commit, candidate, held):
    with TemporaryDirectory(prefix="rtm-paired-novel-schemas-") as directory, ExitStack() as stack:
        root = Path(directory)
        policy = root / "policy.sqlite"
        policies = HELD_POLICIES if held else POLICIES
        setup(policy, policies)
        tools = {name: stack.enter_context(factory(policy)) for name, factory in (("openapi", openapi_tool), ("mcp", mcp_tool))}
        cases = [(protocol, tool, declaration(protocol, mode, tool)) for protocol, tool in tools.items()
                 for mode in range(len(policies[protocol]))]
        if candidate:
            for _, _, (definition, _, _) in cases:
                definition["confirm_instrument_roles"] = True
        manifest, database = root / "scopes.json", root / "ledger.sqlite"
        manifest.write_text(json.dumps({"scopes": [case[0] for _, _, case in cases]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        for name, token in (("viewer", viewer), ("executor", executor)):
            (root / name).write_text(token)
            (root / name).chmod(0o600)
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        reports, revisions, saved = {name: [] for name in tools}, {}, []
        with serve(root, common, database, viewer, executor, startup_timeout=180) as (process, read, write):
            for protocol, tool, case in cases:
                arm = ScopeTrial(read, write, tool, case, independent=True)
                bootstrap = HELD_BOOTSTRAP[arm.kind] if held else BOOTSTRAP
                row, forecasts = collect(arm, candidate, bootstrap)
                reports[protocol].append(row)
                saved.append((arm, forecasts))
                revisions[arm.name] = arm.revision
            if candidate:
                process.kill()
                assert process.wait(timeout=20) < 0
        if candidate:
            with serve(root, common, database, viewer, executor, startup_timeout=180) as (_, _, write):
                for arm, forecasts in saved:
                    arm.writes = write
                    assert all(arm.predict(index) == reply for index, reply in forecasts.items())
        audit = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema", "--db",
                                                    database, *common], timeout=180))
        assert audit == revisions
    gains = {name: mean(r["scores"]["uniformRules"]["brier"] - r["scores"]["learned"]["brier"] for r in rows[:4])
             for name, rows in reports.items()}
    positive = [row for rows in reports.values() for row in rows[:4]]
    gates = {"eachTransportGain": all(gain >= .025 for gain in gains.values()),
             "noRegression": all(r["scores"]["learned"]["brier"] - r["scores"]["uniformRules"]["brier"] <= .005
                                 for rows in reports.values() for r in rows),
             "noWrongLearned": all(r["scores"]["learned"]["wrong"] == 0 for rows in reports.values() for r in rows),
             "singleRoleControl": all(not r["scores"]["learned"]["covered"] for rows in reports.values() for r in rows[4:]),
             "atLeast12AdditionalCorrect": sum(r["additionalCorrect"] for r in positive) >= 12}
    run_id = 466 if held else (464 if candidate else 462)
    report = {"run": run_id, "releaseCommit": commit, "accepted": all(gates.values()), "gates": gates,
              "gainByTransport": gains, "providerReports": reports, "audit": audit, "approvedCustomerCases": 0}
    if held:
        report.update(heldPolicies=policies, candidate=candidate, restartExact=candidate)
    if candidate and not held:
        confirmation_gates = {
            "recoveredAllTwoRoleForecasts": all(r["scores"]["learned"]["covered"] == 24 for r in positive),
            "noWrongLearned": gates["noWrongLearned"], "singleRoleControl": gates["singleRoleControl"],
            "oneConfirmationAndRestoredInEachMissingScope": all(r["confirmations"] == [r["measured"]] and r["confirmationRestored"]
                                                                for rows in reports.values() for r in rows[2:4]),
            "noExtraProbesOnControls": all(not r["confirmations"] for rows in reports.values() for r in rows[:2] + rows[4:]),
            "structureStillExact": all(r["scores"]["structure"]["covered"] == 24 and r["scores"]["structure"]["wrong"] == 0
                                       for rows in reports.values() for r in rows),
        }
        report.update(confirmationGates=confirmation_gates, restartExact=True,
                      confirmationAccepted=all(confirmation_gates.values()))
    return report


def held_comparison(baseline, candidate):
    assert baseline["run"] == candidate["run"] == 466
    assert baseline["releaseCommit"] == candidate["releaseCommit"] and baseline["heldPolicies"] == candidate["heldPolicies"]
    assert not baseline["candidate"] and candidate["candidate"] and candidate["restartExact"]
    reports = {}
    for name, before in baseline["providerReports"].items():
        after = candidate["providerReports"][name]
        for earlier, later in zip(before, after, strict=True):
            assert earlier["policy"] == later["policy"]
            earlier_answers = [(p["index"], p["label"], p["structure"]) for p in earlier["pairs"]]
            later_answers = [(p["index"], p["label"], p["structure"]) for p in later["pairs"]]
            assert earlier_answers == later_answers
            assert earlier["scores"]["learned"]["covered"] <= later["scores"]["learned"]["covered"]
            assert later["scores"]["learned"]["wrong"] == 0
            confirmations = later["confirmations"]
            if confirmations:
                assert len(confirmations) == 1 and later["confirmationRestored"]
                assert later["policy"] < 4 and earlier["scores"]["learned"]["covered"] < 24
            if later["policy"] >= 4:
                assert later["scores"]["learned"]["covered"] == 0
        reports[name] = {"baselineCovered": sum(row["scores"]["learned"]["covered"] for row in before),
                         "candidateCovered": sum(row["scores"]["learned"]["covered"] for row in after),
                         "confirmations": sum(len(row["confirmations"]) for row in after),
                         "baselineBrier": mean(row["scores"]["learned"]["brier"] for row in before),
                         "candidateBrier": mean(row["scores"]["learned"]["brier"] for row in after),
                         "sameEvidenceRuleBrier": mean(row["scores"]["uniformRules"]["brier"] for row in after)}
    return {"run": 466, "releaseCommit": candidate["releaseCommit"], "confirmationGatesPassed": True, "providers": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdio", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--release-commit")
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--held", action="store_true")
    parser.add_argument("--compare-held", type=Path, nargs=2, metavar=("BASELINE", "CANDIDATE"))
    args = parser.parse_args()
    if args.stdio is not None:
        mcp_serve(args.stdio)
    else:
        if args.compare_held:
            report = held_comparison(*(json.loads(path.read_text()) for path in args.compare_held))
        elif None in (args.checkpoint, args.weights, args.release_commit):
            parser.error("A checkpoint, memory weights and code commit are required.")
        else:
            report = run(args.checkpoint, args.weights, args.release_commit, args.candidate, args.held)
        print(json.dumps(report, indent=2, sort_keys=True))
