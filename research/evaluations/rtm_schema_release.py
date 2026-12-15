import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import json
from math import ceil
import os
from pathlib import Path
import secrets
import signal
import socket
import sqlite3
from statistics import median
from subprocess import Popen, TimeoutExpired, run
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
from time import monotonic, perf_counter, sleep

from rtm_schema_model_load import GRID
from rtm_schema_transports import http_endpoint, http_payload, mcp_endpoint, mcp_payload
from test_rtm_service import Client


NAMES = ("bundle", "parcel")
API = "/v2/schema-memories"


def new_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


@contextmanager
def serve(directory, common, database, viewer, executor, *, client_factory=Client, startup_timeout=40, checkout=None):
    port = new_port()
    command = [sys.executable, "-m", "rtm_service", "serve", *common, "--db", str(database), "--port", str(port),
               "--token-file", str(directory / "viewer"), "--executor-token-file", str(directory / "executor")]
    environment = None
    if checkout is not None:
        sources = (checkout, checkout / "tests", checkout / "research/runtime", checkout / "research/evaluations")
        pythonpath = [str(source) for source in sources]
        if existing := os.environ.get("PYTHONPATH"):
            pythonpath.append(existing)
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join(pythonpath)}
    with (directory / "server.log").open("a") as output:
        process = Popen(command, stdout=output, stderr=output, cwd=checkout, env=environment)
        read, write = client_factory(port, viewer, timeout=10), client_factory(port, executor, timeout=10)
        try:
            deadline = monotonic() + startup_timeout
            while monotonic() < deadline and process.poll() is None:
                try:
                    if read.request("GET", "/readyz", auth=False) == (200, {"ready": True}):
                        break
                except (OSError, TimeoutError):
                    pass
                sleep(0.05)
            else:
                raise RuntimeError((directory / "server.log").read_text()[-5000:])
            yield process, read, write
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)


def envelope(schema, payload, index):
    return {"payload": payload(*GRID[index], "release-query"), "context": {}, "schema_sha256": schema.digest}


def event(schema, identity, revision, kind, **data):
    return {"event_id": identity, "expected_revision": revision, "schema_sha256": schema.digest,
            "type": kind, "source": "controlled-read-only-tool-release-test", **data}


def forecast(client, name, schema, payload, query):
    status, body = client.request("POST", f"{API}/{name}/forecast", envelope(schema, payload, query))
    assert status == 200
    return body


def append(client, name, data, *, expected=201):
    status, feedback = client.request("POST", f"{API}/{name}/events", data)
    assert status == expected, (status, feedback)
    return feedback


def train(read, write, name, schema, payload, execute):
    path = f"{API}/{name}/events"
    assert forecast(read, name, schema, payload, 0) == {"status": "abstained", "revision": 0}
    first = event(schema, "unauth", 0, "observe", point=0, rejected=0)
    assert read.request("POST", path, first, auth=False)[0] == 401
    assert read.request("POST", path, first)[0] == 401
    assert write.request("POST", path, {**first, "schema_sha256": "different"})[0] == 409
    assert read.request("GET", f"{API}/{name}/probe")[0] == 401

    accessed = {i for i, (_, cap, mode) in enumerate(GRID) if cap == 2 and not mode}
    revision = 0
    for point in sorted(accessed):
        truth = execute(payload(*GRID[point], "real-bootstrap"))
        receipt = event(schema, f"observation-{point}", revision, "observe", point=point, rejected=truth)
        revision = append(write, name, receipt)["revision"]
    last = None
    for step in range(6):
        status, reply = write.request("GET", f"{API}/{name}/probe")
        assert status == 200 and reply["revision"] == revision
        plan = reply["plan"]
        if plan is None:
            break
        point = plan["point"]
        truth = execute(payload(*GRID[point], "real-intervention"))
        receipt = event(schema, f"intervention-{step}", revision, "probe", point=point, rejected=truth,
                        plan_sha256=plan["plan_sha256"])
        assert write.request("POST", path, {**receipt, "plan_sha256": "wrong-plan"})[0] == 409
        revision = append(write, name, receipt)["revision"]
        assert append(write, name, receipt, expected=200) == {"revision": revision, "replayed": True}
        accessed.add(point)
        last = receipt
    assert last is not None
    queries = sorted(set(range(len(GRID))) - accessed)[::5]
    clean = {i: forecast(read, name, schema, payload, i) for i in queries}
    for i, value in clean.items():
        truth = execute(payload(*GRID[i], "release-after-forecast"))
        assert int(value["probability"] >= 0.5) == truth
    return last, queries, clean


def load(read, write, cases, trained):
    name = NAMES[0]
    schema, payload, execute = cases[name]
    last, queries, clean = trained[name]
    revision = next(iter(clean.values()))["revision"]
    baseline = execute(payload(*GRID[last["point"]], "recheck-before-correction"))
    assert last["rejected"] == baseline
    proposals = [event(schema, f"race-{i}", revision, "correct", target=last["event_id"], rejected=1 - baseline)
                 for i in range(2)]
    with ThreadPoolExecutor(2) as pool:
        statuses = list(pool.map(lambda row: write.request("POST", f"{API}/{name}/events", row)[0], proposals))
    assert sorted(statuses) == [201, 409]
    changed = {i: forecast(read, name, schema, payload, i) for i in queries}
    assert any(changed[i].get("probability") != value.get("probability") for i, value in clean.items())

    barrier = Barrier(5, timeout=25)
    rounds = 10

    def writer():
        by_revision = {revision + 1: changed}
        rev = revision + 1
        for i in range(rounds):
            barrier.wait()
            actual = execute(payload(*GRID[last["point"]], "confirm-during-load"))
            entry = event(schema, f"load-{i}", rev, "correct", target=last["event_id"], rejected=actual if i % 2 == 0 else 1 - actual)
            rev = append(write, name, entry)["revision"]
            by_revision[rev] = {q: forecast(read, name, schema, payload, q) for q in queries}
            barrier.wait()
        receipt = event(schema, "load-final", rev, "correct", target=last["event_id"], rejected=baseline)
        final = append(write, name, receipt)["revision"]
        assert final == rev + 1
        return by_revision, receipt

    def worker(thread):
        observations = []
        for step in range(rounds):
            barrier.wait()
            for i in range(12):
                current = NAMES[(thread + i + step) % 2]
                schema, payload, _ = cases[current]
                possible = trained[current][1]
                query = possible[(thread + i + step) % len(possible)]
                began = perf_counter()
                observed = forecast(read, current, schema, payload, query)
                observations.append((current, query, observed, (perf_counter() - began) * 1000))
            barrier.wait()
        return observations

    start = perf_counter()
    with ThreadPoolExecutor(5) as pool:
        writing = pool.submit(writer)
        reads = [pool.submit(worker, i) for i in range(4)]
        expected, last_receipt = writing.result(timeout=120)
        received = [row for work in reads for row in work.result(timeout=120)]
    wall = perf_counter() - start
    for current, query, value, _ in received:
        if current == name:
            assert value == expected[value["revision"]][query]
        else:
            assert value == trained[current][2][query]
    latency = sorted(row[3] for row in received)
    return {"requests": len(received), "p50Ms": median(latency), "p95Ms": latency[ceil(0.95 * len(latency)) - 1],
            "requestsPerSecond": len(received) / wall, "competingWriters": statuses,
            "revisionMismatches": 0, "observedRevisions": len({(row[0], row[2]["revision"]) for row in received})}, last_receipt


def responses(read, cases, trained):
    return {name: {i: forecast(read, name, cases[name][0], cases[name][1], i) for i in trained[name][1]} for name in NAMES}


def deployment_fixture(http, mcp):
    cases = {NAMES[0]: (http[0], http_payload, http[1]), NAMES[1]: (mcp[0], mcp_payload, mcp[1])}
    manifest = {"scopes": [{"name": name, "schema": schema.document, "compound": False,
                            "points": [{"payload": payload(*point, "configuration"), "context": {}} for point in GRID]}
                           for name, (schema, payload, _) in cases.items()]}
    return cases, manifest


def release(checkpoint, weights):
    with TemporaryDirectory(prefix="rtm-schema-release-") as tmp, http_endpoint() as http, mcp_endpoint() as mcp:
        directory = Path(tmp)
        cases, configuration = deployment_fixture(http, mcp)
        manifest = directory / "scopes.json"
        manifest.write_text(json.dumps(configuration))
        viewer, executor = secrets.token_hex(32), secrets.token_hex(32)
        for label, token in (("viewer", viewer), ("executor", executor)):
            target = directory / label
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as stream:
                stream.write(token)
        database, backup = directory / "active.sqlite3", directory / "backup.sqlite3"
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        trained = {}
        with serve(directory, common, database, viewer, executor) as (process, read, write):
            for name, parameters in cases.items():
                trained[name] = train(read, write, name, *parameters)
            traffic, last = load(read, write, cases, trained)
            final = responses(read, cases, trained)
            assert all(final[name][i]["probability"] == initial["probability"] for name in NAMES
                       for i, initial in trained[name][2].items())
            run([sys.executable, "-m", "rtm_service", "backup", "--db", str(database), "--output", str(backup)], check=True, timeout=25)
            with closing(sqlite3.connect(database)) as connection:
                mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
            process.kill()
            process.wait(timeout=15)
            assert process.returncode == -signal.SIGKILL
        with serve(directory, common, database, viewer, executor) as (_process, read, write):
            assert responses(read, cases, trained) == final
            confirmed = append(write, NAMES[0], last, expected=200)
            assert confirmed["replayed"] and confirmed["revision"] == last["expected_revision"] + 1
            changed = {**last, "rejected": 1 - last["rejected"]}
            assert write.request("POST", f"{API}/{NAMES[0]}/events", changed)[0] == 409
        with serve(directory, common, backup, viewer, executor) as (_process, read, _write):
            assert responses(read, cases, trained) == final
        audits = {}
        for label, source in (("active", database), ("backup", backup)):
            cmd = [sys.executable, "-m", "rtm_service", "audit-schema", *common, "--db", str(source)]
            audits[label] = json.loads(run(cmd, check=True, timeout=45, capture_output=True, text=True).stdout)
        expected = {name: next(iter(final[name].values()))["revision"] for name in NAMES}
        assert audits == {"active": expected, "backup": expected}
    return {"traffic": traffic, "scopes": list(NAMES), "acknowledgedRevisions": expected, "audit": audits,
            "sqliteVersion": sqlite3.sqlite_version, "journalMode": mode, "killRecoveryExact": True,
            "backupRecoveryExact": True, "idempotentAfterRestart": True, "crossRoleAndSchemaDenied": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    signal.alarm(420)
    began = monotonic()
    checks = release(args.checkpoint, args.weights)
    passed = checks["traffic"]["p95Ms"] <= 200
    print(json.dumps({"run": 226, "seconds": monotonic() - began, "decision": "keep" if passed else "discard",
                      **checks}, indent=2))


if __name__ == "__main__":
    main()
