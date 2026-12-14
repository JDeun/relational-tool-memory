"""Exercise the temporal product workflow under a paced Linux service workload."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection, HTTPException
import json
from math import ceil
from pathlib import Path
import secrets
import signal
import sys
from time import monotonic, perf_counter, sleep

from rtm_model.tool_schema import ToolSchema
from rtm_schema_container_soak import (
    DATABASE, VOLUME, assert_calibration, container, docker, hold_lock, resident_kib, staged_model, volume_for,
)
from rtm_schema_release import API, append, event
from rtm_temporal_confirmation import execute
from rtm_temporal_product import open_tool
from rtm_temporal_service_activation import COUNT, DOCUMENT, World, payload, read_forecasts


DURATION = 600


class RecordingWriter:
    def __init__(self, writer, reader, schema, worlds):
        self.writer, self.reader, self.schema = writer, reader, schema
        self.points = {world.name: world.held[:3] for world in worlds}
        self.expected = {}
        for name in self.points:
            self._record(name)

    def _record(self, name):
        points = self.points[name]
        observed = read_forecasts(self.reader, name, self.schema, points)
        for point, forecast in zip(points, observed, strict=True):
            self.expected[(name, forecast["revision"], point)] = forecast

    def request(self, method, path, data=None):
        response = self.writer.request(method, path, data)
        if method == "POST" and path.endswith("/events") and response[0] == 201:
            self._record(path.split("/")[-2])
        return response


def traffic(client, schema, points, deadline, offset):
    count, rows = 0, []
    headers = {"Authorization": f"Bearer {client.token}", "Content-Type": "application/json"}
    started = deadline - DURATION
    next_request = started + offset / 48
    cases = [(scope, point, json.dumps({"payload": payload(point), "context": {}, "schema_sha256": schema.digest}))
             for scope, selected in points.items() for point in selected]
    with closing(HTTPConnection(client.host, client.port, timeout=10)) as connection:
        while monotonic() < deadline:
            sleep(max(0, next_request - monotonic()))
            name, point, body = cases[(count + offset) % len(cases)]
            before = perf_counter()
            try:
                connection.request("POST", f"{API}/{name}/forecast", body, headers)
                response = connection.getresponse()
                status, raw = response.status, response.read()
                result = json.loads(raw) if status == 200 else None
            except (OSError, HTTPException):
                connection.close()
                status, result = 0, None
            rows.append((name, point, status, result, (perf_counter() - before) * 1000))
            count += 1
            elapsed = monotonic() - started
            rate = 10 if elapsed >= 15 and elapsed % 15 < 3 else 6
            next_request = max(next_request + 1 / rate, monotonic())
    return rows


def exercise(reader, writer, schema, worlds):
    recorded = RecordingWriter(writer, reader, schema, worlds)
    start = monotonic()
    deadline = start + DURATION
    persistent, burst, legacy = worlds

    def edits():
        for world, first in ((persistent, 4), (burst, 28)):
            sleep(max(0, start + first - monotonic()))
            world.drive(reader, recorded, schema)
        assert persistent.status(writer)["epoch"] == 1 and burst.status(writer)["epoch"] == 0
        proof = persistent.proof
        with closing(open_tool(persistent.tool_state)) as tool:
            for second in range(56, DURATION - 8, 4):
                sleep(max(0, start + second - monotonic()))
                actual = execute(tool, proof["point"])
                assert actual == proof["rejected"]
                changed = second % 8 == 0
                persistent._send(recorded, schema, "correct", target=proof["event_id"],
                                 rejected=1-actual if changed else actual)
        assert persistent.status(writer)["phase"] == "active"
        assert legacy.status(writer)["epoch"] == 0

    with ThreadPoolExecutor(max_workers=9) as pool:
        edits_done = pool.submit(edits)
        readers = [pool.submit(traffic, reader, schema, recorded.points, deadline, i) for i in range(8)]
        edits_done.result(timeout=DURATION + 30)
        rows = [row for future in readers for row in future.result(timeout=DURATION + 30)]
    good = [row for row in rows if row[2] == 200]
    assert good
    mismatches = sum(recorded.expected.get((name, result["revision"], point)) != result
                     for name, point, _, result, _ in good)
    times = sorted(row[4] for row in good)
    return {"requests": len(rows), "seconds": monotonic() - start, "error_rate": 1 - len(good) / len(rows),
            "errors": dict(Counter(status for _, _, status, _, _ in rows if status != 200)),
            "p95_ms": times[ceil(.95 * len(times)) - 1], "p99_ms": times[ceil(.99 * len(times)) - 1],
            "revision_mismatches": mismatches,
            "observed_states": len({(row[0], row[3]["revision"]) for row in good})}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--image", required=True)
    parser.add_argument("--run", type=int, choices=(267, 270), default=267)
    args = parser.parse_args()
    signal.alarm(1000)
    start = monotonic()
    worlds = [World("live-change", 0, 18, 28, "shift"), World("short-anomaly", 1, 20, 11, "burst"),
              World("steady", 2, 16, 25, "stable")]
    schema = ToolSchema(DOCUMENT)
    points = [{"payload": payload(value), "context": {}} for value in range(COUNT)]
    manifest = {"scopes": [{"name": world.name, "schema": schema.document, "points": points, "compound": False,
                            "temporal_probe_points": world.allowed} for world in worlds]}
    viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
    image = json.loads(docker("image", "inspect", args.image))[0]
    assert (image["Os"], image["Architecture"]) == ("linux", "arm64")
    with staged_model(args.image, args.checkpoint) as (weights, size, staging):
        with volume_for(args.image, manifest, viewer, executor) as database:
            with container(args.image, database, args.checkpoint, viewer, executor, checkpoint_volume=weights,
                           ready_limit=120) as (name, reader, writer, startup):
                assert_calibration(name, "computed")
                for world in worlds:
                    world.bootstrap(reader, writer, schema)
                before = resident_kib(name)
                measurements = exercise(reader, writer, schema, worlds)
                after = resident_kib(name)
                print(json.dumps({"traffic": measurements, "rss_change_kib": after-before}), file=sys.stderr, flush=True)
                current = worlds[0]
                proof = current.proof
                receipt = event(schema, "lock-confirmation", current.revision, "correct", target=proof["event_id"],
                                rejected=proof["rejected"])
                current.revision = hold_lock(name, writer, current.name, receipt)
                saved = {world.name: (world.status(writer), read_forecasts(reader, world.name, schema, world.held))
                         for world in worlds}
                docker("kill", "--signal", "KILL", name)
                assert docker("inspect", name, "--format", "{{.State.ExitCode}}") == "137"
            with container(args.image, database, args.checkpoint, viewer, executor,
                           checkpoint_volume=weights) as (name, reader, writer, recovery):
                assert_calibration(name, "restored")
                restored = {world.name: (world.status(writer), read_forecasts(reader, world.name, schema, world.held))
                            for world in worlds}
                replay = append(writer, current.name, receipt, expected=200)
                exact = saved == restored and replay == {"revision": current.revision, "replayed": True}
            audited = json.loads(docker("run", "--rm", "--network", "none",
                                        "-v", f"{database}:{VOLUME}", "-v", f"{weights}:/opt/model:ro",
                                        args.image, "audit-schema", "--db", DATABASE, "--checkpoint", "/opt/model",
                                        "--schema-manifest", f"{VOLUME}/manifest",
                                        "--memory-weights", "/app/research/models/rtm-persistent-sparse.safetensors"))
    audit_exact = audited == {world.name: world.revision for world in worlds}
    passed = (measurements["requests"] >= 25_000 and measurements["seconds"] >= 600
              and measurements["error_rate"] <= .005 and measurements["p95_ms"] <= 200
              and measurements["p99_ms"] <= 500 and measurements["revision_mismatches"] == 0
              and after - before <= 128 * 1024 and recovery <= 90 and exact and audit_exact)
    print(json.dumps({"run": args.run, "decision": "keep" if passed else "discard", "seconds": monotonic()-start,
                      "image": image["Id"], "device": "linux/arm64", "read_only_nonroot": True, "checkpoint_bytes": size,
                      "staging_seconds": staging, "startup_seconds": startup, "recovery_seconds": recovery,
                      "rss_before_kib": before, "rss_after_kib": after, "traffic": measurements,
                      "kill_recovery_exact": exact, "lock_retry_exact": True, "audit_exact": audit_exact}, indent=2))


if __name__ == "__main__":
    main()
