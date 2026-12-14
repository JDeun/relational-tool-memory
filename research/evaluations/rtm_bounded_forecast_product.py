"""Verify the opted-in bounded forecasts through the actual durable CLI."""

import argparse
import json
from itertools import product
from math import ceil
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter

from rtm_schema_release import API, append, event, serve
from rtm_schema_transports import http_endpoint, http_payload, mcp_endpoint, mcp_payload


def declaration(transport, schema, payload, *, alias=False, bounded=True):
    approved = list(product(range(6), range(6), (False, True)))
    missing = [] if alias else [row for row in approved if row[0] != row[1] and row[1] != 2
                                and (row[0]+2*row[1]) % 4 == 1]
    approved = [row for row in approved if row not in missing]
    points = [{"payload": payload(*row, "registered"), "context": {"secondary_limit": row[1]} if alias else {}}
              for row in approved]
    settings = {"name": transport, "schema": schema.document, "compound": False, "points": points}
    if bounded:
        settings["bounded_forecast"] = True
    return settings, approved, missing


def request(reader, scope, schema, payload, point, context=None):
    body = {"payload": payload(*point, "forecast-check"), "context": context or {}, "schema_sha256": schema.digest}
    route = f"{API}/{scope}/forecast"
    started = perf_counter()
    status, response = reader.request("POST", route, body)
    elapsed = (perf_counter()-started)*1000
    assert status == 200, (status, response)
    return response, elapsed, (route, body, response)


def train(reader, writer, scope, schema, points, approved, execute):
    revision, first = 0, None
    for i, (size, quota, mode) in enumerate(approved):
        if size != 2 and quota == 2 and not mode:
            value = execute(points[i]["payload"])
            identity = f"seed-{i}"
            revision = append(writer, scope, event(schema, identity, revision, "observe", point=i, rejected=value))["revision"]
            if first is None:
                first = (i, value)
    received = 0
    for step in range(12):
        status, response = writer.request("GET", f"{API}/{scope}/probe")
        assert status == 200 and response["revision"] == revision
        choice = response["plan"]
        if choice is None:
            break
        i = choice["point"]
        assert 0 <= i < len(points)
        outcome = execute(points[i]["payload"])
        revision = append(writer, scope, event(schema, f"probe-{step}", revision, "probe", point=i,
                                               rejected=outcome, plan_sha256=choice["plan_sha256"]))["revision"]
        received += 1
    assert first is not None and received > 0
    status, rejected = writer.request("POST", f"{API}/{scope}/events",
                                      event(schema, "invalid-index", revision, "observe", point=len(points), rejected=0))
    assert status == 422 and rejected["error"] == "invalid_evidence"
    registered = {**points[first[0]], "schema_sha256": schema.digest}
    assert reader.request("POST", f"{API}/{scope}/forecast", registered)[1]["status"] == "predicted"
    return revision, first, received


def exercise(reader, writer, scopes, transports):
    audits, last_requests, timings = {}, [], []
    for name, (setting, approved, missing) in scopes.items():
        tool = name.split("-")[0]
        schema, execute, payload = transports[tool]
        revision, first, acquired = train(reader, writer, name, schema, setting["points"], approved, execute)
        bounded = setting.get("bounded_forecast", False)
        alias = name.endswith("-alias")
        if alias:
            policies = [(size, quota) for size in range(1, 5) for quota in (size-1, size+1)] + [(2, 0), (2, 4)]
            cases = [((size, quota, False), {"secondary_limit": 2*size-quota}) for size, quota in policies]
            expected = "abstained"
        else:
            cases = [(point, {}) for point in missing]
            expected = "predicted" if bounded else "abstained"
        predictions = []
        for point, context in cases:
            answer, duration, receipt = request(reader, name, schema, payload, point, context)
            assert answer["status"] == expected and answer["revision"] == revision
            predictions.append((point, answer))
            if expected == "predicted":
                timings.append(duration)
            last_requests.append(receipt)
        actual = [execute(payload(*point, "read-only-gold")) for point, _ in predictions]
        wrong = sum(int(answer["probability"] >= .5) != label for (_, answer), label in zip(predictions, actual, strict=True)
                    if answer["status"] == "predicted")
        assert wrong == 0
        outside, _, receipt = request(reader, name, schema, payload, (12, 9, False),
                                      {"secondary_limit": 9} if alias else {})
        assert outside == {"status": "abstained", "revision": revision}
        last_requests.append(receipt)
        if bounded and not alias:
            point, prior = predictions[0]
            i, observed = first
            revise = append(writer, name, event(schema, "contradiction", revision, "observe", point=i, rejected=1-observed))
            stopped, _, _ = request(reader, name, schema, payload, point)
            assert stopped == {"status": "abstained", "revision": revise["revision"]}
            revision = append(writer, name, event(schema, "withdraw", revise["revision"], "retract",
                                                   target="contradiction"))["revision"]
            resumed, _, _ = request(reader, name, schema, payload, point)
            assert resumed == {**prior, "revision": revision}
            last_requests = [(route, body, {**response, "revision": revision} if route.startswith(f"{API}/{name}/")
                              else response) for route, body, response in last_requests]
        audits[name] = {"revision": revision, "interventions": acquired, "off_grid_cases": len(cases),
                        "predictions": sum(answer["status"] == "predicted" for _, answer in predictions), "wrong": wrong}
    return audits, last_requests, timings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    with (TemporaryDirectory(prefix="rtm-bounded-forecast-") as temp, http_endpoint() as http, mcp_endpoint() as mcp):
        directory = Path(temp)
        transports = {"openapi": (http[0], http[1], http_payload), "mcp": (mcp[0], mcp[1], mcp_payload)}
        scopes = {}
        for name, (schema, _, payload) in transports.items():
            for suffix in ("active", "default", "alias"):
                identifier = f"{name}-{suffix}"
                scopes[identifier] = declaration(identifier, schema, payload, alias=suffix == "alias",
                                                  bounded=suffix != "default")
        manifest = directory / "manifest.json"
        database = directory / "db.sqlite3"
        manifest.write_text(json.dumps({"scopes": [entry[0] for entry in scopes.values()]}))
        viewer, executor = (secrets.token_hex(24) for _ in range(2))
        for file, token in (("viewer", viewer), ("executor", executor)):
            (directory / file).write_text(token)
        options = ("--checkpoint", args.checkpoint, "--schema-manifest", manifest, "--memory-weights", args.weights)
        with serve(directory, options, database, viewer, executor) as (process, reader, writer):
            scopes_result, receipts, timings = exercise(reader, writer, scopes, transports)
            process.kill()
            assert process.wait(timeout=20) != 0
        with serve(directory, options, database, viewer, executor) as (_, reader, _):
            for route, body, response in receipts:
                assert reader.request("POST", route, body) == (200, response)
        command = (sys.executable, "-m", "rtm_service", "audit-schema", "--db", database, *options)
        audited = json.loads(subprocess.check_output(command, timeout=90))
        assert audited == {name: result["revision"] for name, result in scopes_result.items()}
    p95 = sorted(timings)[ceil(.95*len(timings))-1]
    passed = p95 <= 100 and all(scopes_result[f"{name}-active"]["predictions"] == 12 for name in transports)
    print(json.dumps({"run": 297, "decision": "keep" if passed else "discard", "seconds": monotonic()-started,
                      "scope_results": scopes_result, "p95_ms": p95, "force_restart_replayed": len(receipts),
                      "ledger_audit": audited, "mcp_protocol": mcp[2], "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    main()
