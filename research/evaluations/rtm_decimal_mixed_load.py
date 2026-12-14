"""Stress decimal predictions, evidence amendments and shadow replay on one node."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from itertools import product
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, sleep

from rtm_bounded_forecast_mixed_load import prepare, read_work, snapshot, write_work
from rtm_cross_host_schema_recovery import audit
from rtm_decimal_measurement_trial import VALUES, http_payload, http_tool, mcp_payload, mcp_tool
from rtm_exact_decimal_release import PATHS, REFERENCE, declaration, roles
from rtm_schema_release import API, serve
from rtm_service.decimal_json import canonical_decimal_json
from rtm_service.shadow import export, now_utc, stamp
from test_rtm_service import Client


DURATION = 120
WORKERS = 12
ATTEMPTS = 60


def capture(client, observer, schema, payload, execute, cases, start):
    replies = []
    for i in range(ATTEMPTS):
        sleep(max(0., start+2*i-perf_counter()))
        arguments = payload(*cases[i % len(cases)])
        identity = sha256(f"measured-decimal-shadow/{i}".encode()).hexdigest()
        request = {"event": identity, "reference_sha256": REFERENCE, "reference_ppm": 500_000,
                   "forecast": {"schema_sha256": schema.digest, "payload": arguments, "context": {}}}
        status, forecast = client.request("POST", f"{API}/mcp/shadow-forecast", request)
        assert status == 200 and forecast["status"] == "predicted" and forecast["replayed"] is False
        raw = json.dumps(request, separators=(",", ":"))
        literal = json.dumps(arguments["meter"]["used"])
        equivalent = raw.replace(f'"used":{literal}', f'"used":{literal}e0', 1)
        assert equivalent != raw
        assert client.request("POST", f"{API}/mcp/shadow-forecast", raw=equivalent) == (200, {**forecast, "replayed": True})
        outcome = execute(arguments)
        assert int(forecast["probability"] >= .5) == outcome
        status, reply = observer.request("POST", f"{API}/mcp/shadow-outcome",
                                         {"event": identity, "outcome": outcome, "outcome_at": stamp(now_utc())})
        assert status == 201 and reply["replayed"] is False
        replies.append((request, forecast))
    return replies[-1]


def definitions():
    grid = tuple(product(range(6), range(6), (False, True)))
    held = [row for row in grid if row[0] != row[1] and row[1] != 2 and (row[0]+2*row[1]) % 4 == 1]
    return [row for row in grid if row not in held], held


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    with ExitStack() as resources:
        directory = args.directory = Path(resources.enter_context(TemporaryDirectory(prefix="rtm-decimal-load-")))
        layouts = (("openapi", resources.enter_context(http_tool()), http_payload),
                   ("mcp", resources.enter_context(mcp_tool()), mcp_payload))
        grid, held = definitions()
        transports = {}
        for name, (schema, execute, _), raw_payload in layouts:
            def payload(a, b, mode, _marker=None, build=raw_payload):
                return build(VALUES[a], VALUES[b], mode)
            declared, exact = declaration(name, schema, grid, payload, PATHS[name])
            transports[name] = (exact, execute, payload, declared, grid, held)
        manifest, database = directory / "manifest.json", directory / "ledger.sqlite3"
        manifest.write_text(canonical_decimal_json({"scopes": [tool[3] for tool in transports.values()]}))
        viewer, executor, predictor = roles(directory)
        observer = (directory / "observer").read_text()
        settings = directory / "shadow.json"
        capture_config = json.loads(settings.read_text())
        capture_config["capture"]["scopes"] = ["mcp"]
        settings.write_text(json.dumps(capture_config))
        options = ("--checkpoint", args.checkpoint, "--schema-manifest", manifest, "--memory-weights", args.weights,
                   "--shadow-config", settings)
        with serve(directory, options, database, viewer, executor) as (process, reader, writer):
            prepared = prepare(reader, writer, transports)
            shadow, outcome = (Client(reader.port, token) for token in (predictor, observer))
            schema, execute, payload, *_ = transports["mcp"]
            start = perf_counter()
            deadline = start+DURATION
            with ThreadPoolExecutor(WORKERS+2) as pool:
                captured = pool.submit(capture, shadow, outcome, schema, payload, execute, held, start)
                writes = pool.submit(write_work, writer, prepared["openapi"], deadline)
                reads = [pool.submit(read_work, reader, prepared, i, deadline) for i in range(WORKERS)]
                load = [task.result() for task in reads]
                count, revision = writes.result()
                final_request, final_reply = captured.result()
            before = snapshot(reader, prepared)
            assert all(result["status"] == "predicted" for results in before.values() for result in results)
            process.kill()
            assert process.wait(timeout=20) != 0
        with serve(directory, options, database, viewer, executor) as (_, reader, _):
            assert before == snapshot(reader, prepared)
            shadow = Client(reader.port, predictor)
            assert shadow.request("POST", f"{API}/mcp/shadow-forecast", final_request) == (200, {**final_reply, "replayed": True})
        audit_result = audit(database, args)
        assert audit_result == {"openapi": revision, "mcp": prepared["mcp"][2]}
        trace = directory / "trace.jsonl"
        receipt = export(directory / "shadow.sqlite3", trace)
        assert receipt["cases"] == receipt["labeled"] == ATTEMPTS
        assert b'"payload"' not in trace.read_bytes()
    durations = sorted(value for values, _, _ in load for value in values)
    p95, p99 = (durations[ceil(q*len(durations))-1] for q in (.95, .99))
    mismatches = sum(errors for _, errors, _ in load)
    withheld = sum(stopped for _, _, stopped in load)
    passed = len(durations) >= 1500 and count >= 12 and mismatches == 0 and withheld > 0 and p95 <= 100 and p99 <= 250
    print(json.dumps({"run": 314, "decision": "keep" if passed else "discard", "seconds": monotonic()-started,
                      "load_seconds": DURATION, "workers": WORKERS, "reads": len(durations), "contradiction_pairs": count,
                      "reply_or_revision_mismatches": mismatches, "conflicted_reads_withheld": withheld,
                      "p95_ms": p95, "p99_ms": p99, "force_restart_replayed": sum(map(len, before.values())),
                      "shadow_attempts": receipt["cases"], "shadow_exact_replays": ATTEMPTS,
                      "shadow_trace_sha256": receipt["tracesSha256"], "ledger_audit": audit_result,
                      "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    main()
