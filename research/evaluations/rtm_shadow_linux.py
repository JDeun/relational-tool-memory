"""Mix prospective evidence collection with ordinary forecasts on the Linux release."""

import argparse
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import datetime, timedelta
from http.client import HTTPConnection, HTTPException
import json
from math import ceil
from pathlib import Path
import secrets
import select
import signal
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic, perf_counter, sleep

from rtm_field_readiness import evaluate, policy_from
from rtm_field_readiness_fixture import POLICY
from rtm_model.tool_schema import ToolSchema
from rtm_schema_container_soak import DATABASE, LOCK, VOLUME, container, docker, resident_kib, staged_model, volume_for
from rtm_schema_release import API, append, event
from rtm_service.shadow import stamp
from rtm_shadow_capture import REFERENCE, SCHEMA, evaluate_tool, forecast, request
from test_rtm_service import Client


DURATION = 180
SHADOW = f"{VOLUME}/shadow.sqlite3"
SCOPES = {"parcel-one": 17, "parcel-two": 29, "parcel-three": 11}
POINTS = (9, 14, 22, 32, 36)
SEED_SHADOW = """
import base64, json, os, sys
from pathlib import Path
root = Path('/var/lib/rtm')
items = json.load(sys.stdin)
for name, data in items.items():
    path = root / name
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as target:
        target.write(base64.b64decode(data))
    os.chown(path, 10001, 10001)
"""
OUTCOME_TOOL = """
from datetime import datetime, timezone
import json, sqlite3, sys
with sqlite3.connect(':memory:') as tool:
    tool.execute('CREATE TABLE requests(cap INTEGER, body BLOB CHECK(length(body) <= cap))')
    for line in sys.stdin:
        sample = json.loads(line)
        if sample is None:
            print(json.dumps(datetime.now(timezone.utc).isoformat()), flush=True)
            continue
        cap, point = sample
        try:
            tool.execute('INSERT INTO requests VALUES (?, ?)', (cap, bytes(point)))
        except sqlite3.IntegrityError:
            rejected = 1
        else:
            rejected = 0
        print(json.dumps([datetime.now(timezone.utc).isoformat(), rejected]), flush=True)
"""


@contextmanager
def outcome_tool(image):
    command = ("docker", "run", "--rm", "-i", "--network", "none", "--read-only", "--cap-drop", "ALL",
               "--entrypoint", "python", image, "-c", OUTCOME_TOOL)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
        mutex = Lock()

        def observe(sample):
            with mutex:
                process.stdin.write(json.dumps(sample) + "\n")
                process.stdin.flush()
                assert select.select([process.stdout], [], [], 12)[0], "SQLite outcome tool timed out"
                return json.loads(process.stdout.readline())

        try:
            yield observe
        finally:
            process.stdin.close()
            assert process.wait(timeout=15) == 0


def seed_shadow(image, volume, release, predictor, observer):
    config = {"capture": {"capture": secrets.token_hex(32), "source_kind": "fixture", "scopes": list(SCOPES),
                          "release_commit": release, "reference_sha256": REFERENCE, "timeout_ms": 3000},
              "database": "shadow.sqlite3", "key_file": "key", "prediction_token_file": "predictor",
              "outcome_token_file": "observer"}
    material = {"key": secrets.token_bytes(32), "predictor": predictor.encode(), "observer": observer.encode(),
                "shadow.json": json.dumps(config).encode()}
    data = json.dumps({name: b64encode(value).decode() for name, value in material.items()})
    docker("run", "--rm", "-i", "--user", "0:0", "--network", "none", "-v", f"{volume}:{VOLUME}",
           "--entrypoint", "python", image, "-c", SEED_SHADOW, input=data)


def initialize(reader, writer, schema, *, limits=SCOPES):
    expected = {}
    for scope, cap in limits.items():
        for i, point in enumerate((0, cap, cap+1, 49)):
            append(writer, scope, event(schema, f"seed-{i}", i, "observe",
                                        point=point, rejected=evaluate_tool(cap, point)))
        for point in POINTS:
            path, body = f"{API}/{scope}/forecast", forecast(schema, point)
            status, response = reader.request("POST", path, body)
            assert status == 200 and response["status"] == "predicted"
            expected[scope, point] = (path, json.dumps(body), response)
    return expected


def read_traffic(reader, expected, start, index, *, duration=DURATION):
    deadline, target = start+duration, start+index/48
    headers = {"Authorization": f"Bearer {reader.token}", "Content-Type": "application/json"}
    cases, count, rows = tuple(expected.values()), 0, []
    with closing(HTTPConnection(reader.host, reader.port, timeout=12)) as connection:
        while monotonic() < deadline:
            sleep(max(0, target-monotonic()))
            path, body, expected_response = cases[(count+index) % len(cases)]
            moment = perf_counter()
            try:
                connection.request("POST", path, body, headers)
                response = connection.getresponse()
                status, raw = response.status, response.read()
                correct = status == 200 and json.loads(raw) == expected_response
            except (OSError, HTTPException):
                connection.close()
                status, correct = 0, False
            rows.append((status, correct, (perf_counter()-moment)*1000))
            count += 1
            target = max(target + 1/6, monotonic())
    return rows


def put_label(observer, observe, scope, attempt, *, limits=SCOPES):
    point = attempt["forecast"]["payload"]["units"]
    outcome_at, outcome = observe([limits[scope], point])
    record = {"event": attempt["event"], "outcome_at": stamp(datetime.fromisoformat(outcome_at)), "outcome": outcome}
    status, body = observer.request("POST", f"{API}/{scope}/shadow-outcome", record)
    assert status == 201, (status, body)


def write_forecast(predictor, observer, observe, schema, scope, sequence, *, lose_label=False, limits=SCOPES):
    value = request(schema, sequence, POINTS[sequence % len(POINTS)], 500_000)
    path = f"{API}/{scope}/shadow-forecast"
    status, result = predictor.request("POST", path, value)
    if status == 503 and result["error"] == "busy":
        sleep(1.5)
        status, result = predictor.request("POST", path, value)
    assert status == 200 and result["status"] == "predicted"
    if not lose_label:
        put_label(observer, observe, scope, value, limits=limits)
    return scope, value, result


def poll_capture(predictor, observer, observe, schema, start):
    last = None
    names = tuple(SCOPES)
    for step in range(176):
        sleep(max(0, start+step+.25-monotonic()))
        last = write_forecast(predictor, observer, observe, schema, names[step % len(names)], step,
                              lose_label=step == 91)
    return last


def lock_challenge(name, reader, predictor, observer, observe, schema, expected, start, *, sequence=180):
    sleep(max(0, start+80-monotonic()))
    lock = subprocess.Popen(("docker", "exec", name, "python", "-c", LOCK, SHADOW), stdout=subprocess.PIPE, text=True)
    try:
        assert lock.stdout is not None and lock.stdout.readline().strip() == "locked"
        route, _, normal = expected["parcel-one", 14]
        assert reader.request("POST", route, forecast(schema, 14)) == (200, normal)
        path = f"{API}/parcel-one/shadow-forecast"
        value = request(schema, sequence, POINTS[0], 500_000)
        code, error = predictor.request("POST", path, value)
        assert code == 503 and error["error"] == "busy"
        assert lock.wait(timeout=15) == 0
        code, restored = predictor.request("POST", path, value)
        assert code == 200 and restored["status"] == "predicted"
        assert predictor.request("POST", path, value) == (200, {**restored, "replayed": True})
        put_label(observer, observe, "parcel-one", value)
    finally:
        if lock.poll() is None:
            lock.kill()
            lock.wait(timeout=10)
        if lock.stdout is not None:
            lock.stdout.close()


def exercise(name, reader, writer, predictor, observer, observe, schema):
    expected = initialize(reader, writer, schema)
    origin = datetime.fromisoformat(observe(None)) + timedelta(seconds=2)
    start = monotonic()+2
    before = resident_kib(name)
    with ThreadPoolExecutor(max_workers=10) as pool:
        extra = pool.submit(lock_challenge, name, reader, predictor, observer, observe, schema, expected, start)
        capture = pool.submit(poll_capture, predictor, observer, observe, schema, start)
        readers = [pool.submit(read_traffic, reader, expected, start, i) for i in range(8)]
        extra.result(timeout=DURATION+20)
        last = capture.result(timeout=DURATION+20)
        rows = [row for worker in readers for row in worker.result(timeout=DURATION+20)]
    ok = [row for row in rows if row[0] == 200]
    assert ok
    durations = sorted(row[2] for row in ok)
    metrics = {"seconds": monotonic()-start, "requests": len(rows), "error_rate": 1-len(ok)/len(rows),
               "p95_ms": durations[ceil(.95*len(ok))-1], "p99_ms": durations[ceil(.99*len(ok))-1],
               "incorrect": sum(not row[1] for row in ok), "rss_change_kib": resident_kib(name)-before}
    window_gate = {"start": stamp(origin), "window_seconds": 60, "windows": 3, "minimum_labels": 40,
                   "maximum_brier_regression": .02}
    return last, metrics, policy_from({**POLICY, "minimum_window_seconds": 150, "window_gate": window_gate})


def take_export(container_name, destination):
    command = ("exec", container_name, "python", "-m", "rtm_service", "export-shadow", "--db", SHADOW, "--output",
               f"{VOLUME}/{destination.name}")
    metadata = json.loads(docker(*command))
    docker("cp", f"{container_name}:{VOLUME}/{destination.name}", str(destination))
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--run", type=int, choices=(278,), default=278)
    args = parser.parse_args()
    signal.alarm(660)
    start = monotonic()
    schema = ToolSchema(SCHEMA)
    manifest = {"scopes": [{"name": scope, "schema": schema.document, "compound": False,
                            "points": [{"payload": forecast(schema, p)["payload"], "context": {}} for p in range(50)]}
                           for scope in SCOPES]}
    viewer, executor, predict_key, outcome_key = (secrets.token_hex(24) for _ in range(4))
    image = json.loads(docker("image", "inspect", args.image))[0]
    assert (image["Os"], image["Architecture"]) == ("linux", "arm64")
    with (TemporaryDirectory(prefix="rtm-shadow-linux-") as temp, staged_model(args.image, args.checkpoint) as (model, _, _),
          volume_for(args.image, manifest, viewer, executor) as database):
        directory = Path(temp)
        seed_shadow(args.image, database, args.release, predict_key, outcome_key)
        extra = ("--shadow-config", f"{VOLUME}/shadow.json")
        with container(args.image, database, args.checkpoint, viewer, executor, checkpoint_volume=model, ready_limit=120,
                       extra_options=extra) as (name, read, write, startup):
            predictor, observer = Client(read.port, predict_key, timeout=12), Client(read.port, outcome_key, timeout=12)
            with outcome_tool(args.image) as observe:
                last, metrics, policy = exercise(name, read, write, predictor, observer, observe, schema)
            before = directory / "precrash.jsonl"
            metadata_before = take_export(name, before)
            docker("kill", "--signal", "KILL", name)
            assert docker("inspect", name, "--format", "{{.State.ExitCode}}") == "137"
        with container(args.image, database, args.checkpoint, viewer, executor, checkpoint_volume=model,
                       extra_options=extra) as (name, read, _, recovery):
            predictor = Client(read.port, predict_key)
            scope, attempt, result = last
            assert predictor.request("POST", f"{API}/{scope}/shadow-forecast", attempt) == (200, {**result, "replayed": True})
            after = directory / "postcrash.jsonl"
            assert take_export(name, after) == metadata_before and before.read_bytes() == after.read_bytes()
            with after.open("rb") as recorded:
                evaluation = evaluate(recorded, policy)
            assert metadata_before["tracesSha256"] == evaluation["tracesSha256"] and evaluation["cases"] == 177
        audited = json.loads(docker("run", "--rm", "--network", "none",
                                    "-v", f"{database}:{VOLUME}", "-v", f"{model}:/opt/model:ro",
                                    args.image, "audit-schema", "--db", DATABASE, "--checkpoint", "/opt/model",
                                    "--schema-manifest", f"{VOLUME}/manifest",
                                    "--memory-weights", "/app/research/models/rtm-persistent-sparse.safetensors"))
    exact = audited == dict.fromkeys(SCOPES, 4)
    passed = (exact and evaluation["passedMetricGates"] and not evaluation["eligiblePendingSourceVerification"]
              and recovery <= 90 and metrics["requests"] >= 8000 and metrics["seconds"] >= 180
              and metrics["error_rate"] <= .005 and metrics["incorrect"] == 0
              and metrics["p95_ms"] <= 200 and metrics["p99_ms"] <= 500)
    print(json.dumps({"run": args.run, "decision": "keep" if passed else "discard", "seconds": monotonic()-start,
                      "image": image["Id"], "device": "linux/arm64", "startup_seconds": startup,
                      "recovery_seconds": recovery, "capture_export_exact": True, "lock_isolated": True,
                      "original_ledger_exact": exact, "production_forecasts": metrics, "field_metrics": evaluation},
                     indent=2))


if __name__ == "__main__":
    main()
