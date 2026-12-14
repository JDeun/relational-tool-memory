import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from math import ceil
from pathlib import Path
import signal
from statistics import median
from threading import Barrier
from time import monotonic, perf_counter

from rtm_model.qwen import PersistentRTM
from rtm_model.schema_memory import SchemaRTM
from rtm_schema_transports import http_endpoint, http_payload, mcp_endpoint, mcp_payload
from rtm_unlogged_conditions import CAP, brier


GRID = tuple(product(range(5), range(5), (False, True)))


def audit_concurrent(memory, queries, last):
    snapshot = memory.snapshot()
    revision, original = memory.forecast(queries)
    identity, outcome = last
    barrier = Barrier(5, timeout=20)
    rounds, reads_per_round = 12, 20

    def writer():
        revisions = {revision: dict(zip(queries, original, strict=True))}
        changed = False
        for step in range(rounds):
            barrier.wait()
            memory.correct(identity, (1 - outcome) if step % 2 == 0 else outcome)
            version, values = memory.forecast(queries)
            changed |= values != original
            revisions[version] = dict(zip(queries, values, strict=True))
            barrier.wait()
        return revisions, changed

    def reader(number):
        reads = []
        for round_number in range(rounds):
            barrier.wait()
            for j in range(reads_per_round):
                query = queries[(number + j + round_number) % len(queries)]
                start = perf_counter()
                version, (value,) = memory.forecast([query])
                reads.append((version, query, value, (perf_counter() - start) * 1000))
            barrier.wait()
        return reads

    started = perf_counter()
    with ThreadPoolExecutor(5) as pool:
        writers = pool.submit(writer)
        readers = [pool.submit(reader, i) for i in range(4)]
        revisions, changed = writers.result(timeout=90)
        entries = [row for future in readers for row in future.result(timeout=90)]
    duration = perf_counter() - started
    assert changed and all(revisions[version][query] == value for version, query, value, _ in entries)
    memory.restore(json.loads(json.dumps(snapshot)))
    assert memory.snapshot() == snapshot and memory.forecast(queries) == (revision, original)
    durations = sorted(row[3] for row in entries)
    return {"reads": len(entries), "writers": 1, "corrections": rounds, "concurrentReaders": len(readers),
            "revisionMismatches": 0, "restoredExactly": True, "warmP50Ms": median(durations),
            "warmP95Ms": durations[ceil(0.95 * len(durations)) - 1], "warmReadsPerSecond": len(entries) / duration}


def learn_schema(reader, schema, execute, payload):
    points = [schema.measure(payload(*point, "measurement"), context={}) for point in GRID]
    model = SchemaRTM(reader, schema.digest, points)
    seen = {i for i, (_, limit, bit) in enumerate(GRID) if limit == 2 and not bit}
    for i in sorted(seen):
        model.observe(f"observed-{i}", i, execute(payload(*GRID[i], "initial")))
    last = None
    for step in range(CAP):
        check = model.plan()
        if check is None:
            break
        outcome = execute(payload(*GRID[check.point], "controlled"))
        last = (f"intervention-{step}", outcome, check.point)
        model.record(last[0], check, outcome)
        seen.add(check.point)
    assert last is not None
    return model, points, last, sorted(set(range(len(GRID))) - seen)[::3]


def replay(reader, endpoint, payload):
    with endpoint() as (schema, execute, _):
        model, _, last, queries = learn_schema(reader, schema, execute, payload)
        started = perf_counter()
        _, predictions = model.forecast(queries)
        cold = (perf_counter() - started) * 1000
        expected = [execute(payload(*GRID[i], "new-value")) for i in queries]
        unchanged = model.snapshot()
        try:
            model.restore({**unchanged, "schema_sha256": "changed"})
        except ValueError:
            assert model.snapshot() == unchanged
        else:
            raise AssertionError("A snapshot with a changed schema was accepted.")
        return {**brier(predictions, expected), "coldBatchMs": cold,
                "usedRealTools": True, "changedSchemaRejected": True, **audit_concurrent(model, queries, last[:2])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    signal.alarm(300)
    started = monotonic()
    reader = PersistentRTM.load(args.checkpoint, args.weights, scope="anonymous-schema-run-220")
    reports = {"openapi": replay(reader, http_endpoint, http_payload), "mcp": replay(reader, mcp_endpoint, mcp_payload)}
    passed = all(arm["brier"] <= 0.02 and arm["covered"] == arm["queries"] for arm in reports.values())
    assert sum(arm["queries"] for arm in reports.values()) >= 24
    print(json.dumps({"run": 220, "seconds": monotonic() - started, "weightsSha256": reader.weights_digest,
                      "trafficSource": "local read-only fixtures and generated concurrent client requests",
                      "reports": reports, "decision": "keep" if passed else "discard"}, indent=2))


if __name__ == "__main__":
    main()
