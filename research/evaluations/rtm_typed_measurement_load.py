"""Load the ARM64 deployment while withdrawing and re-acquiring a live instrument."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from math import ceil
from pathlib import Path
import secrets
import sqlite3
from time import monotonic, sleep

from rtm_decimal_measurement_trial import http_payload, http_tool, mcp_payload, mcp_tool
from rtm_schema_container_soak import container, docker, staged_model, volume_for
from rtm_schema_release import API
from rtm_typed_instrument_container import AUDIT
from rtm_typed_instrument_release import Case, GRID, HELD, SCHEMA, payload, read_measurement


DURATION = 120
WORKERS = 12
RATE = 48


def measurements(source, channels, sample):
    return {name: read_measurement(source, name, sample) for name in channels}


def workload(reader, writer, source, cases):
    requests, expected = [], {}
    for case in cases:
        rows = case.snapshot(reader, source)
        assert all(row["status"] == "predicted" for row in rows)
        expected[case.name] = {case.revision: rows}
        path = f"{API}/{case.name}/forecast"
        for index, sample in enumerate(HELD):
            requests.append((case.name, index, path, {"schema_sha256": SCHEMA.digest, "payload": payload(sample),
                                                      "context": {}, "measurements": measurements(source, case.channels, sample)}))

    edited = cases[0]
    baseline = expected[edited.name][edited.revision]
    origin = monotonic() + .5

    def read(number):
        rows = []
        for sequence in range(number, DURATION*RATE, WORKERS):
            sleep(max(0, origin + sequence/RATE - monotonic()))
            scope, index, path, body = requests[(sequence + sequence//WORKERS) % len(requests)]
            started = monotonic()
            code, response = reader.request("POST", path, body)
            rows.append((scope, index, code, response, (monotonic()-started)*1000))
        return rows

    cycles = 10
    with ThreadPoolExecutor(max_workers=WORKERS) as workers:
        readers = [workers.submit(read, number) for number in range(WORKERS)]
        for cycle in range(cycles):
            sleep(max(0, origin + 5 + cycle*11 - monotonic()))
            edited.send(writer, "unmeasure", instrument="capacity")
            expected[edited.name][edited.revision] = [{"status": "abstained", "revision": edited.revision} for _ in HELD]
            sleep(2)
            plan = edited.plan(writer, "instrument-plan")
            assert plan["instrument"] == "capacity" and plan["decimal"]["places"] == 2
            readings = [read_measurement(source, "capacity", sample) for sample in GRID]
            edited.send(writer, "measure", instrument="capacity", values=readings, plan_sha256=plan["plan_sha256"])
            expected[edited.name][edited.revision] = [{**row, "revision": edited.revision} for row in baseline]
        rows = [row for future in readers for row in future.result()]
    mismatches = sum(code != 200 or response != expected[scope].get(response.get("revision"), [None]*len(HELD))[index]
                     for scope, index, code, response, _ in rows)
    withheld = sum(code == 200 and response.get("status") == "abstained" for _, _, code, response, _ in rows)
    observed_pauses = len({response["revision"] for scope, _, code, response, _ in rows
                           if scope == edited.name and code == 200 and response.get("status") == "abstained"})
    isolated = sum(scope == cases[1].name and code == 200 and response.get("status") == "predicted"
                   for scope, _, code, response, _ in rows)
    intervals = sorted(row[-1] for row in rows)
    return {"attempts": len(rows), "withdrawal_cycles": cycles, "withdrawn_revisions_seen": observed_pauses,
            "withheld_while_withdrawn": withheld, "isolated_predictions": isolated, "mismatches": mismatches,
            "p95_ms": intervals[ceil(.95*len(intervals))-1], "p99_ms": intervals[ceil(.99*len(intervals))-1]}, expected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--release-commit", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    image, = json.loads(docker("image", "inspect", args.image))
    assert image["Architecture"] == "arm64" and image["Config"]["Labels"]["org.opencontainers.image.revision"] == args.release_commit
    viewer, executor = (secrets.token_hex(24) for _ in range(2))
    cases = [Case("openapi", True), Case("mcp", True)]
    manifest = {"scopes": [case.declaration() for case in cases]}
    with (closing(sqlite3.connect(":memory:")) as source,
          staged_model(args.image, args.checkpoint) as (model_volume, _, _),
          volume_for(args.image, manifest, viewer, executor) as volume,
          http_tool() as (_, http, _), mcp_tool() as (_, mcp, _)):
        source.execute("CREATE TABLE policy (profile TEXT PRIMARY KEY, capacity INTEGER NOT NULL, theme INTEGER NOT NULL)")
        source.executemany("INSERT INTO policy VALUES (?, ?, ?)", (("east", 12, 8), ("west", 52, 4)))
        with container(args.image, volume, args.checkpoint, viewer, executor, checkpoint_volume=model_volume) as (name, reader, writer, _):
            cases[0].run(reader, writer, source, http, http_payload)
            cases[1].run(reader, writer, source, mcp, mcp_payload)
            load, expected = workload(reader, writer, source, cases)
            docker("kill", name)
        with container(args.image, volume, args.checkpoint, viewer, executor, checkpoint_volume=model_volume) as (
                name, reader, _, recovery):
            assert all(case.snapshot(reader, source) == expected[case.name][case.revision] for case in cases)
            audits = json.loads(docker("exec", name, "python", "-m", "rtm_service", *AUDIT))
            assert audits == {case.name: case.revision for case in cases}
    passed = (load["attempts"] >= 5000 and load["isolated_predictions"] >= 2000 and load["withdrawn_revisions_seen"] == 10
              and load["mismatches"] == 0 and load["p95_ms"] <= 100 and load["p99_ms"] <= 250 and recovery <= 90)
    print(json.dumps({"run": 326, "decision": "keep" if passed else "discard", "release_commit": args.release_commit,
                      "image": image["Id"], "load_seconds": DURATION, "recovery_seconds": recovery, **load,
                      "audit": audits, "replayed_responses": len(cases)*len(HELD), "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    main()
