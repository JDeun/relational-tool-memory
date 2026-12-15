"""Drive real versioned tool evidence and concurrent learned reads on GB10."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from rtm_field_readiness import quantiles
from rtm_schema_dual_instruments import PROFILES, declaration
from rtm_schema_release import API, serve
from rtm_schema_versioned_execution import initialize, mcp_provider, openapi_provider, provider_journal
from rtm_schema_versioned_hypothesis_retention import BoundTrial
from test_rtm_service import Client


WINDOW, WINDOWS = 60, 3
READERS, READ_RATE, WRITE_RATE = 2, 12, 2


def arrival_times(start, rate):
    for offset in range(WINDOW * WINDOWS * rate):
        scheduled = start + offset / rate
        if scheduled > (now := monotonic()):
            sleep(scheduled - now)
        instant = monotonic()
        if instant >= start + WINDOW * WINDOWS:
            return
        yield instant, int((instant - start) // WINDOW), offset


def read_load(start, arm, expected, token, offset):
    client = Client(arm.writes.port, token)
    route = f"{API}/{arm.name}/hypothesis-forecast"
    cases = tuple(expected)
    queries = {index: {**arm.query(index), "policy_version": arm.policy} for index in cases}
    timings = [[] for _ in range(WINDOWS)]
    revision = arm.revision
    mismatches = 0
    for instant, window, serial in arrival_times(start, READ_RATE):
        index = cases[(serial + offset) % len(cases)]
        status, body = client.request("POST", route, queries[index])
        elapsed = (monotonic() - instant) * 1000
        timings[window].append(elapsed)
        if status != 200:
            mismatches += 1
            continue
        received_revision = body.get("revision", -1)
        mismatches += received_revision < revision or body != {**expected[index], "revision": received_revision}
        revision = received_revision
    return timings, mismatches


def write_load(start, arm):
    seed = min(arm.touched)
    expected = arm.actuals[seed]
    counts = [0] * WINDOWS
    last = None
    for _, window, _ in arrival_times(start, WRITE_RATE):
        actual = arm.execute_point(seed)
        assert actual == expected
        last = arm.record("load-observation", "observe", point=seed, rejected=actual)
        counts[window] += 1
    return counts, last


def mixed(arms, expected, executor):
    start = monotonic() + .25
    with ThreadPoolExecutor(max_workers=len(arms) * (1 + READERS)) as pool:
        writers = {name: pool.submit(write_load, start, arm) for name, arm in arms.items()}
        readers = {name: [pool.submit(read_load, start, arm, expected[name], executor, i) for i in range(READERS)]
                   for name, arm in arms.items()}
        completed = {name: item.result() for name, item in writers.items()}
        reads = {name: [item.result() for item in items] for name, items in readers.items()}

    performance = {}
    for name in arms:
        counts, _ = completed[name]
        windows = []
        for window in range(WINDOWS):
            samples = [elapsed for timings, _ in reads[name] for elapsed in timings[window]]
            p95, p99 = quantiles(samples) if samples else (None, None)
            accepted = (counts[window] >= .9 * WRITE_RATE * WINDOW
                        and len(samples) >= .9 * READ_RATE * READERS * WINDOW
                        and p95 is not None and p95 <= 40 and p99 <= 80)
            windows.append({"reads": len(samples), "writes": counts[window], "p95Ms": p95, "p99Ms": p99,
                            "accepted": accepted})
        performance[name] = {"windows": windows, "mismatches": sum(count for _, count in reads[name])}
    return performance, completed


def run(checkpoint, weights, commit):
    with TemporaryDirectory(prefix="rtm-hypothesis-mixed-") as directory, ExitStack() as stack:
        root = Path(directory)
        paths = {name: root / f"{name}.sqlite" for name in ("http", "mcp")}
        for path in paths.values():
            initialize(path, PROFILES)
            stack.enter_context(provider_journal(path, True))
        transports = {"http": stack.enter_context(openapi_provider(paths["http"], evidence_scope="http", profile_routed=True)),
                      "mcp": stack.enter_context(mcp_provider(paths["mcp"], evidence_scope="mcp", profile_routed=True,
                                                             provider_wal=True))}
        cases = {name: declaration(name, transport[0], 0) for name, transport in transports.items()}
        for scope, _, _ in cases.values():
            scope.update(bind_policy_version=True, require_versioned_measurements=True, require_execution_receipts=True)
        manifest = root / "scopes.json"
        manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        database = root / "ledger.sqlite"
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, "--versioned-execution-scope", "http", "--versioned-execution-scope", "mcp")
        with serve(root, options, database, viewer, executor, startup_timeout=180) as (process, read, write):
            arms = {name: BoundTrial(read, write, transport, cases[name]) for name, transport in transports.items()}
            expected = {}
            for name, arm in arms.items():
                arm.run_plan()
                held = sorted(set(range(len(arm.rows))) - arm.touched)
                expected[name] = {index: arm.predict(index) for index in held}
                assert len(held) >= 12 and all(reply["status"] == "tentative" for reply in expected[name].values())
            performance, completed = mixed(arms, expected, executor)
            http, mcp = arms["http"], arms["mcp"]
            last = completed["http"][1]
            target, actual, point = last["event_id"], last["rejected"], last["point"]
            unaffected = {index: mcp.predict(index) for index in expected["mcp"]}
            http.record("bad-edit", "correct", target=target, rejected=1-actual)
            assert all(http.predict(index)["status"] == "abstained" for index in expected["http"])
            assert {index: mcp.predict(index) for index in unaffected} == unaffected
            assert http.execute_point(point) == actual
            http.record("restored-edit", "correct", target=target, rejected=actual)
            restored = {name: {index: {**reply, "revision": arms[name].revision} for index, reply in forecasts.items()}
                        for name, forecasts in expected.items()}
            process.kill()
            assert process.wait(timeout=20) < 0
        with serve(root, options, database, viewer, executor, startup_timeout=180) as (_, _, write):
            for name, arm in arms.items():
                arm.writes = write
                assert {index: arm.predict(index) for index in restored[name]} == restored[name]
        audit = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema", "--db",
                                                    database, *common], timeout=180))
        assert audit == {name: arm.revision for name, arm in arms.items()}, audit
    accepted = all(scope["mismatches"] == 0 and all(row["accepted"] for row in scope["windows"])
                   for scope in performance.values())
    return {"run": 461, "releaseCommit": commit, "accepted": accepted, "storage": "GB10 disk, SQLite 3.51.3 WAL",
            "windowSeconds": WINDOW, "scopes": performance, "audit": audit, "isolatedCorrection": True,
            "restartRestored": True, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.release_commit), indent=2, sort_keys=True))
