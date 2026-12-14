"""Measure concurrent bounded reads while one real tool scope is corrected."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from math import ceil
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, sleep

from rtm_bounded_forecast_product import declaration, request, train
from rtm_schema_release import append, event, serve
from rtm_schema_transports import http_endpoint, http_payload, mcp_endpoint, mcp_payload


DURATION = 120
WORKERS = 12


def prepare(reader, writer, transports):
    prepared = {}
    for name, (schema, execute, payload, settings, grid, queries) in transports.items():
        revision, first, _ = train(reader, writer, name, schema, settings["points"], grid, execute)
        expected = []
        for point in queries:
            result, _, _ = request(reader, name, schema, payload, point)
            assert result["revision"] == revision and result["status"] == "predicted"
            actual = execute(payload(*point, "native-held-gold"))
            assert int(result["probability"] >= .5) == actual
            expected.append((point, result["probability"]))
        prepared[name] = (schema, payload, revision, first, expected)
    return prepared


def read_work(reader, prepared, worker, deadline):
    durations, mismatches, abstained = [], 0, 0
    names = tuple(prepared)
    while perf_counter() < deadline:
        index = len(durations)+worker
        name = names[index % 2]
        schema, payload, expected_revision, _, checks = prepared[name]
        point, probability = checks[(index//2) % len(checks)]
        result, milliseconds, _ = request(reader, name, schema, payload, point)
        revision = result["revision"]
        allowed = revision == expected_revision if name == "mcp" else revision >= expected_revision
        stopped = (revision-expected_revision) % 2 == 1
        expected = {"status": "abstained", "revision": revision} if stopped else {
            "status": "predicted", "revision": revision, "probability": probability}
        mismatches += int(not allowed or result != expected)
        abstained += int(result["status"] == "abstained")
        durations.append(milliseconds)
    return durations, mismatches, abstained


def write_work(writer, openapi_scope, deadline):
    schema, _, revision, (point, actual), _ = openapi_scope
    count = 0
    while perf_counter() < deadline:
        identity = f"load-contradiction-{count}"
        receipt = append(writer, "openapi", event(schema, identity, revision, "observe", point=point, rejected=1-actual))
        sleep(.25)
        receipt = append(writer, "openapi", event(schema, f"withdraw-{count}", receipt["revision"], "retract", target=identity))
        revision = receipt["revision"]
        count += 1
        sleep(.25)
    return count, revision


def snapshot(reader, prepared):
    return {name: [request(reader, name, schema, payload, point)[0] for point, _ in expected]
            for name, (schema, payload, _revision, _first, expected) in prepared.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    with (TemporaryDirectory(prefix="rtm-bounded-mixed-load-") as root, http_endpoint() as http, mcp_endpoint() as mcp):
        directory = Path(root)
        transports = {name: (schema, execute, payload, *declaration(name, schema, payload))
                      for name, (schema, execute), payload in (("openapi", http[:2], http_payload),
                                                               ("mcp", mcp[:2], mcp_payload))}
        manifest, database = directory / "manifest.json", directory / "rtm.sqlite3"
        manifest.write_text(json.dumps({"scopes": [row[3] for row in transports.values()]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        for name, token in (("viewer", viewer), ("executor", executor)):
            (directory / name).write_text(token)
        options = ("--checkpoint", args.checkpoint, "--schema-manifest", manifest, "--memory-weights", args.weights)
        with serve(directory, options, database, viewer, executor) as (process, reader, writer):
            prepared = prepare(reader, writer, transports)
            deadline = perf_counter()+DURATION
            with ThreadPoolExecutor(WORKERS+1) as pool:
                writes = pool.submit(write_work, writer, prepared["openapi"], deadline)
                reads = [pool.submit(read_work, reader, prepared, i, deadline) for i in range(WORKERS)]
                load = [task.result() for task in reads]
                count, revision = writes.result()
            before = snapshot(reader, prepared)
            assert all(result["status"] == "predicted" for rows in before.values() for result in rows)
            process.kill()
            assert process.wait(timeout=20) != 0
        with serve(directory, options, database, viewer, executor) as (_, reader, _):
            assert snapshot(reader, prepared) == before
        command = (sys.executable, "-m", "rtm_service", "audit-schema", "--db", database, *options)
        audited = json.loads(subprocess.check_output(command, timeout=90))
        assert audited == {"openapi": revision, "mcp": prepared["mcp"][2]}
    durations = sorted(value for values, _, _ in load for value in values)
    p95, p99 = (durations[ceil(q*len(durations))-1] for q in (.95, .99))
    errors = sum(errors for _, errors, _ in load)
    stopped = sum(stopped for _, _, stopped in load)
    passed = len(durations) >= 1500 and count >= 12 and errors == 0 and stopped > 0 and p95 <= 100 and p99 <= 250
    print(json.dumps({"run": 301, "decision": "keep" if passed else "discard", "seconds": monotonic()-started,
                      "load_seconds": DURATION, "workers": WORKERS, "reads": len(durations), "contradictions": count,
                      "withdrawals": count, "abstained_reads": stopped, "reply_or_revision_mismatches": errors,
                      "p95_ms": p95, "p99_ms": p99, "force_restart_replayed": sum(map(len, before.values())),
                      "ledger_audit": audited, "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    main()
