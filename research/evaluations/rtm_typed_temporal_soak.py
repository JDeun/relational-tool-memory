"""Measure typed epoch isolation, correction, and restart under sustained reads."""

import argparse
import json
import os
import platform
import secrets
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, sleep

from qwen35_checkpoint import FILES, REVISION
from rtm_schema_release import API, append, serve
from rtm_schema_typed_execution import (
    VERSION,
    actual,
    execution_event,
    provider_db,
    query,
    token,
)
from rtm_schema_typed_temporal import (
    FAULTS,
    SCOPES,
    WITNESSES,
    declaration,
    finish,
    prepare,
    providers,
    replace_documents,
    temporal,
)
from rtm_typed_failure_training import digest

RUN = 514
DURATION = 600
FIRST_EDIT = 16
EDIT_INTERVAL = 4
CONNECTIONS = 8
PERSISTENT = "typed-persistent-http-json"
NAMES = (PERSISTENT, "typed-transient-mcp-csv", "typed-mixed-http-csv", "binary-stable-mcp-json")
QUERIES = (("execution-outcome", 4), ("execution-outcome", 8), ("versioned-forecast", 9))


def request_data(scope, endpoint, point):
    if endpoint == "execution-outcome":
        return {"point": point, "policy_version": VERSION}
    return {"policy_version": VERSION, "attempt": token(scope, f"load-held-{point}"), "forecast": query(point)}


def read_cases(writer, scope):
    values = {}
    for endpoint, point in QUERIES:
        status, response = writer.request("POST", f"{API}/{scope}/{endpoint}", request_data(scope, endpoint, point))
        assert status == 200, (scope, endpoint, status, response)
        values[endpoint, point] = response
    assert len({row["revision"] for row in values.values()}) == 1
    return values


class RecordingWriter:
    def __init__(self, writer):
        self.writer = writer
        self.states = {}
        for scope in NAMES:
            self.capture(scope)

    def capture(self, scope):
        for (endpoint, point), value in read_cases(self.writer, scope).items():
            self.states[scope, endpoint, point, value["revision"]] = value

    def request(self, method, path, data=None):
        status, response = self.writer.request(method, path, data)
        if method == "POST" and path.endswith("/events") and status == 201:
            self.capture(path.split("/")[-2])
        return status, response


def traffic(writer, start, deadline, offset):
    headers = {"Authorization": f"Bearer {writer.token}", "Content-Type": "application/json"}
    cases = [(scope, endpoint, point, json.dumps(request_data(scope, endpoint, point)))
             for scope in NAMES for endpoint, point in QUERIES]
    next_call = start + offset / 48
    rows = []
    with closing(HTTPConnection(writer.host, writer.port, timeout=10)) as client:
        while monotonic() < deadline:
            sleep(max(0, min(next_call, deadline) - monotonic()))
            if monotonic() >= deadline:
                break
            scope, endpoint, point, request = cases[(len(rows) * 5 + offset) % len(cases)]
            began = perf_counter()
            try:
                client.request("POST", f"{API}/{scope}/{endpoint}", request, headers)
                response = client.getresponse()
                status, body = response.status, response.read()
                result = json.loads(body) if status == 200 else None
            except (OSError, HTTPException, ValueError):
                client.close()
                status, result = 0, None
            rows.append((scope, endpoint, point, status, result, (perf_counter() - began) * 1000))
            elapsed = monotonic() - start
            rate = 10 if elapsed >= 15 and elapsed % 15 < 3 else 6
            next_call = max(next_call + 1 / rate, monotonic())
    return rows


def edits(recorded, tools, provider, prepared, start):
    reports = {scope: finish(recorded, tools, provider, scope, prepared[scope]) for scope in NAMES}
    proof = next(row["event"]["event_id"] for row in reports[PERSISTENT]["records"] if row["purpose"] == "confirmed-0")
    point = WITNESSES[0]
    receipt = None
    changed = restored = 0
    for index, second in enumerate(range(FIRST_EDIT, DURATION - 2 * EDIT_INTERVAL, EDIT_INTERVAL)):
        sleep(max(0, start + second - monotonic()))
        invalid = index % 2 == 0
        replace_documents(provider, PERSISTENT, (point,), defects_code=1 if invalid else 2)
        evidence = actual(tools, PERSISTENT, point, f"soak-proof-{index}", scopes=SCOPES)
        assert evidence["outcome"] == 1 and evidence["failure_code"] == ("syntax" if invalid else "limit")
        revision = temporal(recorded, PERSISTENT)["revision"]
        receipt = execution_event(evidence, revision, "correct", target=proof)
        committed = append(recorded, PERSISTENT, receipt)
        value = recorded.states[PERSISTENT, "execution-outcome", 4, committed["revision"]]
        if invalid:
            assert value["status"] == "abstained"
            changed += 1
        else:
            assert value["status"] == "observed" and value["failure_code"] == "limit"
            restored += 1
    assert temporal(recorded, PERSISTENT)["phase"] == "active" and changed == restored > 0
    return receipt, changed, restored


def exercise(writer, tools, provider, prepared):
    recorded = RecordingWriter(writer)
    start = monotonic()
    deadline = start + DURATION
    with ThreadPoolExecutor(max_workers=CONNECTIONS + 1) as pool:
        mutation = pool.submit(edits, recorded, tools, provider, prepared, start)
        readers = [pool.submit(traffic, writer, start, deadline, offset) for offset in range(CONNECTIONS)]
        receipt, altered, restored = mutation.result(timeout=DURATION + 30)
        rows = [row for reader in readers for row in reader.result(timeout=DURATION + 30)]
    good = [row for row in rows if row[3] == 200]
    assert good
    times = sorted(row[5] for row in good)
    observed = {(name, data["revision"]) for name, _, _, _, data, _ in good}
    mistakes = sum(recorded.states.get((name, endpoint, point, data["revision"])) != data
                   for name, endpoint, point, _, data, _ in good)
    metrics = {"requests": len(rows), "seconds": monotonic() - start, "errorRate": 1 - len(good) / len(rows),
               "errors": dict(Counter(status for _, _, _, status, _, _ in rows if status != 200)),
               "requestsByEndpoint": dict(Counter(row[1] for row in rows)),
               "p95Ms": times[ceil(.95 * len(times)) - 1], "p99Ms": times[ceil(.99 * len(times)) - 1],
               "revisionMismatches": mistakes, "observedRevisions": len(observed),
               "typeProofInvalidations": altered, "typeProofRestorations": restored}
    return metrics, receipt


def rss_kib(pid):
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    raise RuntimeError("The running service did not expose VmRSS.")


def state(writer):
    return {scope: (temporal(writer, scope), read_cases(writer, scope)) for scope in NAMES}


def run(checkpoint, weights, release):
    assert platform.system() == "Linux" and platform.machine() in ("aarch64", "arm64") and os.geteuid() != 0
    with TemporaryDirectory(prefix="rtm-typed-temporal-soak-") as folder:
        root = Path(folder)
        provider, database = root / "provider.db", root / "ledger.db"
        provider_db(provider, scopes={scope: SCOPES[scope] for scope in NAMES}, faults=FAULTS)
        manifest = root / "scopes.json"
        manifest.write_text(json.dumps({"scopes": [declaration(scope) for scope in NAMES]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(arg for scope in NAMES for arg in ("--versioned-execution-scope", scope)))
        with providers(provider) as tools, serve(root, options, database, viewer, executor, startup_timeout=180) as (pid, _, writer):
            prepared = {scope: prepare(writer, tools, provider, scope) for scope in NAMES}
            before = rss_kib(pid.pid)
            metrics, receipt = exercise(writer, tools, provider, prepared)
            after = rss_kib(pid.pid)
            print(json.dumps({"traffic": metrics, "rssIncreaseKib": after - before}), file=sys.stderr, flush=True)
            saved = state(writer)
            restart = monotonic()
            pid.kill()
            assert pid.wait(timeout=20) < 0
        with serve(root, options, database, viewer, executor, startup_timeout=180) as (_, _, writer):
            recovery = monotonic() - restart
            recovered = state(writer) == saved
            replay = append(writer, PERSISTENT, receipt, expected=200)
            exactly_once = replay == {"revision": saved[PERSISTENT][0]["revision"], "replayed": True}
        audited = subprocess.run((sys.executable, "-m", "rtm_service", "audit-schema", "--db", str(database), *common),
                                 capture_output=True, text=True, check=True, timeout=180)
        audit = json.loads(audited.stdout)
    precise = audit == {scope: state_["revision"] for scope, (state_, _) in saved.items()}
    accepted = (metrics["requests"] >= 25_000 and metrics["seconds"] >= 600 and metrics["errorRate"] <= .005
                and metrics["p95Ms"] <= 200 and metrics["p99Ms"] <= 500 and metrics["revisionMismatches"] == 0
                and after - before <= 128 * 1024 and recovery <= 90 and recovered and exactly_once and precise)
    return {"run": RUN, "releaseCommit": release, "architecture": platform.machine(), "accepted": accepted, "traffic": metrics,
            "rssBeforeKib": before, "rssAfterKib": after, "recoverySeconds": recovery, "exactRecovery": recovered,
            "exactReplay": exactly_once, "exactAudit": precise, "journalAudit": audit,
            "checkpointRevision": REVISION, "checkpointFilesSha256": FILES, "memoryWeightsSha256": digest(weights)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.release_commit), indent=2, sort_keys=True))
