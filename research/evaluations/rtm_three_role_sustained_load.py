"""Measure concurrent three-role forecasts, signed writes and restart recovery."""

import argparse
import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from functools import partial
from http.client import HTTPException
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep

import rtm_grouped_memory_training as grouped
import rtm_schema_joint_readout as supplier
from rtm_field_readiness import quantiles
from rtm_matched_route_revalidation import persistent_http_tool
from rtm_schema_conditional_forecast import TRIALS as CONDITIONAL_TRIALS
from rtm_schema_conditional_forecast import qualify as qualify_condition
from rtm_schema_context_condition import TRIALS as CONTEXT_TRIALS, ContextTrial
from rtm_schema_joint_grid_challenge import CHALLENGE, ROLES, score, seed_and_plan
from rtm_schema_joint_rollover import AdaptiveTrial, NEXT_VERSION, switch_policy
from rtm_schema_release import API, event, serve
from rtm_service.ledger import Ledger, sqlite_connection
from test_rtm_service import Client


WINDOW = 60
READERS, READ_RATE, WRITE_RATE = 2, 12, 2
NEXT_CONDITION = (3, 2)
NEXT_CONTEXT_CONDITION = (4, 2)


def arrivals(start, windows, rate):
    for index in range(windows * WINDOW * rate):
        scheduled = start + index / rate
        window = index // (WINDOW * rate)
        if scheduled > (now := monotonic()):
            sleep(scheduled - now)
        if monotonic() < start + (window + 1) * WINDOW:
            yield index, window, scheduled


def reader(start, windows, arm, expected, token, offset):
    client = Client(arm.writes.port, token)
    route = f"{API}/{arm.name}/hypothesis-forecast"
    queries = {point: {**arm.query(point), "policy_version": arm.policy} for point in expected}
    points = tuple(queries)
    latencies = [[] for _ in range(windows)]
    in_window = [0] * windows
    failures = [0] * windows
    revision = arm.revision
    for index, window, scheduled in arrivals(start, windows, READ_RATE):
        point = points[(index + offset) % len(points)]
        try:
            status, answer = client.request("POST", route, queries[point])
        except (HTTPException, OSError):
            failures[window] += 1
            continue
        completed = monotonic()
        latencies[window].append((completed - scheduled) * 1000)
        received = answer.get("revision", -1) if isinstance(answer, dict) else -1
        correct = status == 200 and received >= revision and answer == {**expected[point], "revision": received}
        failures[window] += not correct
        in_window[window] += correct and completed <= start + (window + 1) * WINDOW
        revision = max(revision, received)
    return latencies, in_window, failures


def writer(start, windows, arm):
    training = tuple(point for point in sorted(arm.touched) if arm.rows[point]["bad"])
    expected = {point: arm.actuals[point] for point in training}
    completed, in_window = [0] * windows, [0] * windows
    previous = -1
    for index, window, _ in arrivals(start, windows, WRITE_RATE):
        if window != previous and previous >= 0:
            print(f"{arm.name} window {previous + 1}: {in_window[previous]} signed writes on time", file=sys.stderr, flush=True)
        previous = window
        point = training[index % len(training)]
        actual = arm.execute_point(point)
        assert actual == expected[point]
        arm.record("sustained-observation", "observe", point=point, rejected=actual)
        completed[window] += 1
        in_window[window] += monotonic() <= start + (window + 1) * WINDOW
    return completed, in_window


def mixed_load(arms, stable, token, windows):
    start = monotonic() + .5
    with ThreadPoolExecutor(max_workers=len(arms) * (1 + READERS)) as pool:
        writes = {role: pool.submit(writer, start, windows, arm) for role, arm in arms.items()}
        reads = {role: [pool.submit(reader, start, windows, arm, stable[role], token, i) for i in range(READERS)]
                 for role, arm in arms.items()}
        reports = {}
        for role, writers in writes.items():
            write_total, write_on_time = writers.result()
            clients = [job.result() for job in reads[role]]
            rows = []
            for window in range(windows):
                times = [value for latency, _, _ in clients for value in latency[window]]
                p95, p99 = quantiles(times) if times else (None, None)
                read_count = sum(count[window] for _, count, _ in clients)
                failures = sum(errors[window] for _, _, errors in clients)
                accepted = (read_count >= .9 * READ_RATE * READERS * WINDOW
                            and write_on_time[window] >= .9 * WRITE_RATE * WINDOW and failures == 0
                            and p95 is not None and p95 <= 40 and p99 <= 80)
                rows.append({"readResponses": len(times), "readsOnTime": read_count, "writeResponses": write_total[window],
                             "writesOnTime": write_on_time[window], "readMismatchesOrFailures": failures,
                             "scheduledP95Ms": p95, "scheduledP99Ms": p99, "accepted": accepted})
            reports[role] = rows
    return reports


def peer_reads(stop, observing, arm, expected):
    points = tuple(expected)
    reads = 0
    while not stop.is_set():
        point = points[reads % len(points)]
        assert arm.predict(point) == expected[point]
        reads += 1
        observing.set()
        stop.wait(.04)
    return reads


def interrupt_append(process, database, arm):
    point = next(point for point in sorted(arm.touched) if arm.rows[point]["bad"])
    outcome = arm.execute_point(point)
    proof = arm.receipts.pop(point)
    request = event(arm.schema, proof["attempt"], arm.revision, "observe", point=point, rejected=outcome,
                    policy_version=arm.policy, receipt=proof, source=proof["attempt"])
    submitted = Event()

    def append():
        submitted.set()
        try:
            return arm.request("POST", "events", request)
        except (HTTPException, OSError):
            return None

    with ThreadPoolExecutor(max_workers=1) as pool, sqlite_connection(database, write=True):
        response = pool.submit(append)
        assert submitted.wait(2)
        sleep(.05)
        assert not response.done()
        killed = monotonic()
        supplier.stop(process)
    assert response.result() is None
    return request, killed


def run(checkpoint, weights, release, *, windows, workdir=None, request_conditions=False, context_conditions=False):
    conditions = ({role: (*trial, list(supplier.CONTEXT_PATHS[role])) for role, trial in CONTEXT_TRIALS.items()}
                  if context_conditions else CONDITIONAL_TRIALS if request_conditions else {})
    next_condition = NEXT_CONTEXT_CONDITION if context_conditions else NEXT_CONDITION
    trial_type = ContextTrial if context_conditions else AdaptiveTrial
    with TemporaryDirectory(prefix="rtm-three-role-sustained-", dir=workdir) as folder, ExitStack() as resources:
        root = Path(folder)
        databases = {role: root / f"{role}.sqlite" for role in ROLES}
        for role, database in databases.items():
            mask = conditions[role][0] if conditions else CHALLENGE[role]
            supplier.initialize_provider(database, mask=mask)
        http_conditions = None
        mcp_args = (str(databases["mcp"]), "--cube")
        if conditions:
            http_conditions = {supplier.VERSION: conditions["http"][1:3], NEXT_VERSION: next_condition}
            mcp_args += ("--request-condition", *map(str, conditions["mcp"][1:3]))
        if context_conditions:
            mcp_args += ("--context-condition",)
        endpoints = {
            "http": resources.enter_context(persistent_http_tool(
                publication=supplier.PROTOCOL_API, endpoint=supplier.ENDPOINT,
                provider=partial(supplier.provider, databases["http"], "http", cube=True,
                                 request_conditions=http_conditions, context_condition=context_conditions))),
            "mcp": resources.enter_context(grouped.mcp_tool(
                supplier.__file__, arguments=mcp_args, structured=True)),
        }
        cases = {role: supplier.declaration(role, cube=True, replicas=8 if conditions else 6,
                                            context_condition=context_conditions) for role in ROLES}
        for case, _ in cases.values():
            case[0].update(adaptive_joint_probes=True, require_complete_joint_grid=True, three_role_joint_readout=True)
            if conditions:
                case[0]["discover_request_condition"] = True
            if context_conditions:
                case[0]["prioritize_condition_contrasts"] = True
        clients = {role: supplier.provider_adapter(role, schema, endpoints[role], cube=True)
                   for role, (_, schema) in cases.items()}
        viewer, executor = token_hex(24), token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        manifest, database = root / "scopes.json", root / "ledger.sqlite"
        manifest.write_text(json.dumps({"scopes": [case[0] for case, _ in cases.values()]}))
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(part for scope in supplier.SCOPES.values() for part in ("--versioned-execution-scope", scope)))
        with serve(root, options, database, viewer, executor, startup_timeout=280) as (process, read, write):
            arms = {role: trial_type(read, write, clients[role][0], case) for role, (case, _) in cases.items()}
            qualified = {}
            for role, arm in arms.items():
                if conditions:
                    _, cut, _, field = conditions[role]
                    qualified[role] = qualify_condition(arm, role, cut, field, context_condition=context_conditions)
                else:
                    seed_and_plan(arm, role)
                    qualified[role] = score(arm, mask=CHALLENGE[role], expected="three-role", expected_roles=set(arm.channels))
            stable = {role: result["forecasts"] for role, result in qualified.items()}
            started = datetime.now(timezone.utc).isoformat()
            load = mixed_load(arms, stable, executor, windows)
            ended = datetime.now(timezone.utc).isoformat()
            for role, arm in arms.items():
                stable[role] = {point: {**reply, "revision": arm.revision} for point, reply in stable[role].items()}
                assert supplier.read_all(arm, stable[role]) == stable[role]
            active, peer = arms["http"], arms["mcp"]
            mcp_revision = peer.revision
            stop, observing = Event(), Event()
            with ThreadPoolExecutor(max_workers=1) as pool:
                watcher = pool.submit(peer_reads, stop, observing, peer, stable["mcp"])
                try:
                    assert observing.wait(5)
                    switch_policy(active, databases["http"], {"forecasts": stable["http"]}, 150, NEXT_VERSION)
                    if conditions:
                        transitioned = qualify_condition(active, "http", next_condition[0], conditions["http"][3],
                                                         context_condition=context_conditions)
                    else:
                        seed_and_plan(active, "http", seed=54)
                        transitioned = score(active, mask=150, expected="three-role", expected_roles=set(active.channels))
                    stable["http"] = transitioned["forecasts"]
                    sleep(.55)
                finally:
                    stop.set()
                isolated_reads = watcher.result()
            assert isolated_reads >= 12 and peer.revision == mcp_revision
            interrupted, killed = interrupt_append(process, database, peer)
        ledger = Ledger(database)
        before, _ = ledger.get(peer.name)
        assert before in (mcp_revision, mcp_revision + 1)
        with serve(root, options, database, viewer, executor, startup_timeout=280) as (_, read, write):
            for arm in arms.values():
                arm.reads, arm.writes = read, write
            status, result = peer.request("POST", "events", interrupted)
            assert status == (200 if before == mcp_revision + 1 else 201) and result["revision"] == mcp_revision + 1
            assert peer.request("POST", "events", interrupted) == (200, {"revision": mcp_revision + 1, "replayed": True})
            peer.revision = result["revision"]
            for role, arm in arms.items():
                expected = {point: {**reply, "revision": arm.revision} for point, reply in stable[role].items()}
                assert supplier.read_all(arm, expected) == expected
            recovery_seconds = monotonic() - killed
        audit = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema",
                                                    "--db", database, *common], timeout=600))
        assert audit == {arm.name: arm.revision for arm in arms.values()}
        with closing(sqlite3.connect(database)) as db:
            journal = db.execute("PRAGMA journal_mode").fetchone()[0]
            matches, = db.execute("SELECT count(*) FROM events WHERE name=? AND event_id=?",
                                  (peer.name, interrupted["event_id"])).fetchone()
            assert matches == 1
        result = {"run": 646 if context_conditions else 640 if request_conditions else 631,
                "release": release, "windows": windows,
                "windowSeconds": WINDOW, "loadStartedUtc": started,
                "loadEndedUtc": ended, "accepted": all(row["accepted"] for rows in load.values() for row in rows)
                and recovery_seconds <= 90, "load": load, "recoverySeconds": recovery_seconds,
                "serviceJournal": journal, "sqliteVersion": sqlite3.sqlite_version, "transitionIsolatedReads": isolated_reads,
                "transitionHeldCorrect": len(transitioned["forecasts"]), "restartRestored": True, "interruptedAppendCount": matches,
                "appendWasCommittedBeforeRestart": before != mcp_revision, "audit": audit,
                "verifiedSupplierSignatures": {role: len(evidence) for role, (_, evidence) in clients.items()}}
        if conditions:
            result["conditionalQualification"] = {role: condition_summary(trial) for role, trial in qualified.items()}
            result["transitionedCondition"] = condition_summary(transitioned)
        return result


def condition_summary(trial):
    return {"condition": next(iter(trial["forecasts"].values()))["request_condition"],
            "heldBelowAndAbove": trial["countsBelowAndAbove"], "interventions": len(trial["probes"]),
            "forecastDigest": trial["forecastDigest"], "largestDeltaFromDirectTable": trial["largestDeltaFromDirectTable"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--windows", type=int, default=15)
    parser.add_argument("--workdir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--request-conditions", action="store_true")
    mode.add_argument("--context-conditions", action="store_true")
    args = parser.parse_args()
    if args.windows < 1:
        parser.error("--windows must be positive")
    print(json.dumps(run(args.checkpoint, args.weights, args.release, windows=args.windows, workdir=args.workdir,
                         request_conditions=args.request_conditions, context_conditions=args.context_conditions),
                     indent=2, sort_keys=True))
