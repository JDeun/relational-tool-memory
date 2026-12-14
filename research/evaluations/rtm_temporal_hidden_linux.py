"""Exercise conditioned forecasts on the Linux release after a measurement-stage crash."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection, HTTPException
import json
from math import ceil
from pathlib import Path
import secrets
import signal
from statistics import mean
from time import monotonic, perf_counter, sleep

from rtm_model.tool_schema import ToolSchema
from rtm_schema_container_soak import DATABASE, VOLUME, assert_calibration, container, docker, staged_model, volume_for
from rtm_schema_release import API, event
from rtm_temporal_hidden_variable import CATALOG, DOCUMENT, GRID, Scenario, payload


DURATION = 120


def scenario_requests(reader, schema, cases, selected):
    requests = []
    for case, result in zip(cases, selected, strict=True):
        with closing(case.tool()) as tool:
            for point in case.held:
                actual = {name: case.measure(tool, name, point) for name in result["acquired"]}
                body = {"schema_sha256": schema.digest, "payload": payload(point), "context": {}}
                route = f"{API}/{case.scope}/forecast"
                requests.append((route, {**body, "measurements": actual}, case.forecast(reader, point, measurements=actual)))
                omitted = case.forecast(reader, point)
                assert omitted["status"] == "abstained"
                requests.append((route, body, omitted))
    return [(route, json.dumps(body), expected) for route, body, expected in requests]


def load(reader, requests):
    start = monotonic()
    deadline = start + DURATION

    def worker(index):
        delay, count, rows = start + index / 48, 0, []
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {reader.token}"}
        with closing(HTTPConnection(reader.host, reader.port, timeout=10)) as connection:
            while monotonic() < deadline:
                sleep(max(0, delay - monotonic()))
                path, body, expected = requests[(count + index) % len(requests)]
                began = perf_counter()
                try:
                    connection.request("POST", path, body, headers)
                    answer = connection.getresponse()
                    status, data = answer.status, answer.read()
                    valid = status == 200 and json.loads(data) == expected
                except (OSError, HTTPException):
                    connection.close()
                    status, valid = 0, False
                rows.append((status, valid, (perf_counter()-began)*1000))
                count += 1
                delay = max(delay + 1/6, monotonic())
        return rows

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = [row for batch in pool.map(worker, range(8)) for row in batch]
    ok = [row for row in rows if row[0] == 200]
    assert ok
    duration = sorted(row[2] for row in ok)
    return {"seconds": monotonic()-start, "requests": len(rows), "error_rate": 1-len(ok)/len(rows),
            "incorrect": sum(not row[1] for row in ok), "p95_ms": duration[ceil(.95*len(ok))-1],
            "p99_ms": duration[ceil(.99*len(ok))-1]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    signal.alarm(600)
    start = monotonic()
    schema = ToolSchema(DOCUMENT)
    cases = [Scenario(index, schema) for index in range(4)]
    points = [{"payload": payload(i), "context": {}} for i in range(len(GRID))]
    manifest = {"scopes": [
        {"name": case.scope, "schema": schema.document, "compound": False, "points": points,
         "temporal_probe_points": case.probe, "instrumentation": CATALOG} for case in cases
    ]}
    viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
    image = json.loads(docker("image", "inspect", args.image))[0]
    assert (image["Os"], image["Architecture"]) == ("linux", "arm64")
    with staged_model(args.image, args.checkpoint) as (checkpoint, _, _):
        with volume_for(args.image, manifest, viewer, executor) as database:
            with container(args.image, database, args.checkpoint, viewer, executor, checkpoint_volume=checkpoint,
                           ready_limit=120) as (name, reader, writer, startup):
                assert_calibration(name, "computed")
                writer.timeout = 60
                for case in cases:
                    case.trigger(reader, writer)
                first = cases[0]
                awaiting = first.plan(writer, "temporal-plan")
                plan = first.plan(writer, "instrument-plan")["plan"]
                with closing(first.tool()) as tool:
                    receipt = first.receipt(tool, plan)
                docker("kill", "--signal", "KILL", name)
                assert docker("inspect", name, "--format", "{{.State.ExitCode}}") == "137"
            with container(args.image, database, args.checkpoint, viewer, executor,
                           checkpoint_volume=checkpoint) as (name, reader, writer, recovery):
                assert_calibration(name, "restored")
                writer.timeout = 60
                assert first.plan(writer, "temporal-plan") == awaiting
                stale = event(schema, "before-process-crash", first.revision, "measure", **receipt)
                code, body = writer.request("POST", f"{API}/{first.scope}/events", stale)
                assert code == 409 and body["error"] == "stale_measurement"
                selected = [case.advance(reader, writer) for case in cases]
                requests = scenario_requests(reader, schema, cases, selected)
                measured = load(reader, requests)
            audited = json.loads(docker("run", "--rm", "--network", "none",
                                        "-v", f"{database}:{VOLUME}", "-v", f"{checkpoint}:/opt/model:ro",
                                        args.image, "audit-schema", "--db", DATABASE, "--checkpoint", "/opt/model",
                                        "--schema-manifest", f"{VOLUME}/manifest",
                                        "--memory-weights", "/app/research/models/rtm-persistent-sparse.safetensors"))
    correct = audited == {case.scope: case.revision for case in cases}
    score = mean(row["heldout"]["brier"] for row in selected)
    passed = (all(row["epoch"] == 1 and row["phase"] == "active" and "quota" in row["acquired"] for row in selected)
              and score <= .08 and recovery <= 90 and correct and measured["seconds"] >= DURATION
              and measured["requests"] >= 4000 and measured["error_rate"] <= .005
              and measured["incorrect"] == 0 and measured["p95_ms"] <= 200 and measured["p99_ms"] <= 500)
    print(json.dumps({"run": 272, "decision": "keep" if passed else "discard", "seconds": monotonic()-start,
                      "image": image["Id"], "device": "linux/arm64", "startup_seconds": startup,
                      "recovery_seconds": recovery, "audit_exact": correct, "stale_plan_rejected": True,
                      "mean_brier": score, "scopes": selected, "traffic": measured}, indent=2))


if __name__ == "__main__":
    main()
