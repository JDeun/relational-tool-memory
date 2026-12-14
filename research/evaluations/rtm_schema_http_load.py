import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from math import ceil
import json
import os
from pathlib import Path
import secrets
import signal
import socket
from statistics import median
from tempfile import TemporaryDirectory
from threading import Barrier, Thread
from time import monotonic, perf_counter, sleep

import uvicorn

from rtm_model.qwen import PersistentRTM
from rtm_model.schema_http import schema_app
from rtm_model.schema_memory import SchemaRTM
from rtm_schema_model_load import GRID, learn_schema
from rtm_schema_transports import http_endpoint, http_payload
from rtm_unlogged_conditions import brier
from test_rtm_service import Client


PATH = "/v2/schema-memories/bundle/forecast"


@contextmanager
def live_cases(cases, *, prewarm):
    token = secrets.token_hex(32)
    app = schema_app(cases, token.encode(), prewarm=prewarm)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False, lifespan="on", ws="none"))
        worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            deadline = monotonic() + 30
            while not server.started and worker.is_alive() and monotonic() < deadline:
                sleep(0.02)
            assert server.started
            yield Client(listener.getsockname()[1], token, timeout=20)
        finally:
            server.should_exit = True
            worker.join(timeout=10)


def live(schema, memory):
    return live_cases({"bundle": (schema, memory)}, prewarm=False)


def request(schema, point):
    return {"payload": http_payload(*GRID[point], "http-client"), "context": {}, "schema_sha256": schema.digest}


def inspect_errors(client, schema, query):
    body = request(schema, query)
    assert client.request("POST", PATH, body, auth=False)[0] == 401
    assert client.request("POST", PATH, {**body, "rejected": 1})[0] == 422
    assert client.request("POST", PATH, {**body, "payload": {}})[0] == 422
    assert client.request("POST", PATH, {**body, "schema_sha256": "other"})[0] == 409
    outside = {**body, "payload": http_payload(100, 100, False, "outside-grid")}
    assert client.request("POST", PATH, outside)[1]["status"] == "abstained"


def compare_traffic(client, schema, memory, queries, last):
    identity, correct, _ = last
    barrier = Barrier(5, timeout=20)
    rounds = 8

    def synchronized_writes():
        revision, values = memory.forecast(queries)
        by_revision = {revision: dict(zip(queries, values, strict=True))}
        for index in range(rounds):
            barrier.wait()
            memory.correct(identity, 1 - correct if index % 2 == 0 else correct)
            revision, values = memory.forecast(queries)
            by_revision[revision] = dict(zip(queries, values, strict=True))
            barrier.wait()
        return by_revision

    def simultaneous_reads(number):
        rows = []
        for turn in range(rounds):
            barrier.wait()
            for offset in range(10):
                query = queries[(number + turn + offset) % len(queries)]
                began = perf_counter()
                status, decoded = client.request("POST", PATH, request(schema, query))
                elapsed = (perf_counter() - began) * 1000
                assert status == 200
                rows.append((query, decoded, elapsed))
            barrier.wait()
        return rows

    started = perf_counter()
    with ThreadPoolExecutor(5) as pool:
        writer = pool.submit(synchronized_writes)
        readers = [pool.submit(simultaneous_reads, index) for index in range(4)]
        by_revision = writer.result(timeout=90)
        entries = [item for future in readers for item in future.result(timeout=90)]
    wall = perf_counter() - started
    assert len(by_revision) == rounds + 1
    for query, decoded, _ in entries:
        expected = by_revision[decoded["revision"]][query]
        assert decoded.get("probability") == expected
        assert decoded["status"] == ("abstained" if expected is None else "predicted")
    timings = sorted(entry[2] for entry in entries)
    return {"warmP50Ms": median(timings), "warmP95Ms": timings[ceil(0.95 * len(timings)) - 1],
            "warmRequestsPerSecond": len(entries) / wall, "requests": len(entries), "mixedRevisions": len(by_revision),
            "revisionMismatches": 0, "readers": 4}


def evaluate(reader):
    with http_endpoint() as (schema, execute, _):
        memory, points, last, queries = learn_schema(reader, schema, execute, http_payload)
        with live(schema, memory) as client:
            started = perf_counter()
            status, first = client.request("POST", PATH, request(schema, queries[0]))
            cold = (perf_counter() - started) * 1000
            assert status == 200 and first["status"] == "predicted"
            inspect_errors(client, schema, queries[0])
            baseline = [client.request("POST", PATH, request(schema, i))[1]["probability"] for i in queries]
            expected = [execute(http_payload(*GRID[i], "unseen-tool-payload")) for i in queries]
            assert execute(http_payload(*GRID[last[2]], "verify-correction")) == last[1]
            traffic = compare_traffic(client, schema, memory, queries, last)
            stable = [client.request("POST", PATH, request(schema, i))[1] for i in queries]
        assert [row["probability"] for row in stable] == baseline
        with TemporaryDirectory() as directory:
            snapshot = Path(directory) / "scope.json"
            with snapshot.open("w") as file:
                json.dump(memory.snapshot(), file)
                file.flush()
                os.fsync(file.fileno())
            rebuilt = SchemaRTM(reader, schema.digest, points)
            rebuilt.restore(json.loads(snapshot.read_text()))
            with live(schema, rebuilt) as client:
                restored = [client.request("POST", PATH, request(schema, i))[1] for i in queries]
            assert restored == stable
    return {"coldRequestMs": cold, "holdout": brier(baseline, expected), "traffic": traffic,
            "invalidAndUnauthorizedRejected": True, "diskSnapshotReplayExact": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    signal.alarm(300)
    started = monotonic()
    reader = PersistentRTM.load(args.checkpoint, args.weights, scope="assessment-221")
    report = evaluate(reader)
    passed = report["traffic"]["warmP95Ms"] <= 200 and report["traffic"]["requests"] >= 256
    print(json.dumps({"run": 221, "seconds": monotonic() - started,
                      "trafficSource": "local HTTP with four concurrent request threads, no customer data",
                      **report, "decision": "keep" if passed else "discard"}, indent=2))


if __name__ == "__main__":
    main()
