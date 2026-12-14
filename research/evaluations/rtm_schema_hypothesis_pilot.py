"""Check the opt-in forecast path on GB10 with two active tool scopes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from math import ceil
from pathlib import Path
import secrets
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier
from time import monotonic, perf_counter, sleep

from rtm_schema_dual_instruments import (API, HELD_PROFILES, PROFILES, ScopeTrial, declaration, mcp_tool, openapi_tool, serve)


def measure_load(arms, samples, duration):
    http, mcp = arms["pilot-http"], arms["pilot-mcp"]
    http_index, http_expected = samples[http.name]
    mcp_index, mcp_expected = samples[mcp.name]
    initial = http.revision
    mcp_query, http_query = mcp.query(mcp_index), http.query(http_index)
    withdrawn = {"status": "abstained"}
    channel = http.channels[0]
    waits = Barrier(7, timeout=15)
    deadline = monotonic() + duration

    def read(arm, query, expected):
        elapsed, fallback, abstained, revision_races = [], 0, 0, 0
        waits.wait()
        base = f"{API}/{arm.name}"
        while monotonic() < deadline:
            started = perf_counter()
            status, receipt = arm.writes.request("POST", f"{base}/instrument-receipt", query)
            assert status == 200, (status, receipt)
            status, result = arm.reads.request("POST", f"{base}/forecast", {**query, "instrument_receipt": receipt})
            elapsed.append((perf_counter() - started) * 1000)
            assert status == 200, (status, result)
            if arm is http:
                revision = result.pop("revision")
                assert initial <= receipt["revision"] <= revision, (receipt, result, revision)
                raced = receipt["revision"] != revision
                revision_races += raced
                expected_at_revision = withdrawn if raced or (revision - initial) % 2 else expected
                assert result == expected_at_revision, (revision, result, expected_at_revision)
            else:
                assert receipt["revision"] == expected["revision"], receipt
                assert result == expected, (result, expected)
            fallback += result["status"] == "tentative"
            abstained += result["status"] == "abstained"
        return elapsed, fallback, abstained, revision_races

    def rotate():
        cycles = 0
        waits.wait()
        while monotonic() < deadline:
            del http.measured[channel]
            http.record(f"pilot-withdraw-{cycles}", "unmeasure", instrument=channel)
            sleep(.15)
            http.acquire()
            cycles += 1
            sleep(.15)
        return cycles

    with ThreadPoolExecutor(max_workers=7) as pool:
        reads = [pool.submit(read, http, http_query, http_expected) for _ in range(3)]
        reads += [pool.submit(read, mcp, mcp_query, mcp_expected) for _ in range(3)]
        cycles = pool.submit(rotate)
        reports = [result.result() for result in reads]
        restored = cycles.result()
    milliseconds = sorted(ms for elapsed, *_ in reports for ms in elapsed)
    p95, p99 = (milliseconds[ceil(len(milliseconds) * p) - 1] for p in (.95, .99))
    assert restored >= 20 and p95 <= 40 and p99 <= 80, (restored, p95, p99)
    assert all(attempts and filled > 0 for attempts, filled, *_ in reports)
    assert all(abstained > 0 for _, _, abstained, _ in reports[:3])
    assert all(abstained == 0 for _, _, abstained, _ in reports[3:])
    return {"requests": len(milliseconds), "p95Ms": p95, "p99Ms": p99, "withdrawRestoreCycles": restored,
            "tentativeResponses": sum(row[1] for row in reports), "abstentions": sum(row[2] for row in reports),
            "revisionRacesAbstained": sum(row[3] for row in reports), "timedFreshReceiptAndForecast": True,
            "crossScopeErrors": 0, "httpErrors": 0}


def exercise(root, checkpoint, weights, duration, *, held):
    control = root / "conditions.sqlite"
    profiles = HELD_PROFILES if held else PROFILES
    with closing(sqlite3.connect(control)) as db:
        db.execute("CREATE TABLE settings(kind INTEGER, profile TEXT, gate_a INTEGER, gate_b INTEGER)")
        db.executemany("INSERT INTO settings VALUES (0, ?, ?, ?)",
                       [(profile, i % 2 if held else i // 2, i // 2 if held else i % 2)
                        for i, profile in enumerate(profiles)])
        db.commit()
    with openapi_tool(control, held=held) as http, mcp_tool(control, held=held) as mcp:
        definitions = {"pilot-http": http, "pilot-mcp": mcp, "disabled": http}
        cases = {name: declaration(name, tool, 0, profiles) for name, tool in definitions.items()}
        manifest, database = root / "manifest.json", root / "active.sqlite"
        manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
        tokens = secrets.token_hex(32), secrets.token_hex(32)
        for key, token in zip(("viewer", "executor"), tokens, strict=True):
            (root / key).write_text(token)
            (root / key).chmod(0o600)
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, "--hypothesis-fallback-scope", "pilot-http", "--hypothesis-fallback-scope", "pilot-mcp")
        arms, baselines, candidates = {}, {}, {}
        with serve(root, common, database, *tokens, startup_timeout=150) as (_, reads, writes):
            for name, tool in definitions.items():
                arm = ScopeTrial(reads, writes, tool, cases[name], independent=True)
                arm.run_plan(permit_unmeasured=held)
                indices = sorted(set(range(len(arm.rows))) - arm.touched)
                baselines[name] = {i: arm.predict(i, route="forecast") for i in indices}
                candidates[name] = {i: arm.predict(i) for i in indices}
                arms[name] = arm
        samples, rollback_samples, preserved, fills = {}, {}, 0, 0
        with serve(root, options, database, *tokens, startup_timeout=150) as (_, reads, writes):
            for name, arm in arms.items():
                arm.reads, arm.writes = reads, writes
                for index, baseline in baselines[name].items():
                    result = arm.predict(index, route="forecast")
                    if baseline["status"] == "predicted" or name == "disabled":
                        assert result == baseline, (name, index, result, baseline)
                        preserved += 1
                        continue
                    candidate = candidates[name][index]
                    expected = {field: candidate[field] for field in ("status", "revision", "probability") if field in candidate}
                    if candidate["status"] == "abstained":
                        assert result == baseline, (name, index, result, baseline)
                        preserved += 1
                        rollback_samples.setdefault(name, index)
                        continue
                    assert result == baseline
                    query = arm.query(index)
                    status, receipt = arm.request("POST", "instrument-receipt", query)
                    assert status == 200 and receipt["revision"] == arm.revision
                    status, result = arm.request("POST", "forecast", {**query, "instrument_receipt": receipt}, reader=True)
                    assert status == 200 and result == expected and expected["status"] == "tentative", (
                        name, index, result, expected)
                    truth = arm.execute(arm.payloads[index])
                    assert int(result["probability"] >= .5) == truth, (truth, result)
                    if name == "pilot-http":
                        expected = {field: value for field, value in expected.items() if field != "revision"}
                    samples[name] = index, expected
                    rollback_samples[name] = index
                    fills += 1
                sample = next(iter(baselines[name]))
                assert arm.request("POST", "hypothesis-forecast", arm.query(sample), reader=True)[0] == 401
                assert arm.request("POST", "instrument-receipt", arm.query(sample), reader=True)[0] == 401
                assert arm.request("GET", "probe", reader=True)[0] == 401
                assert arm.request("POST", "events", {}, reader=True)[0] == 401
                if name != "disabled":
                    rollback_samples.setdefault(name, sample)
            coverage_passed = fills >= 12 and len(samples) == 2
            soak = measure_load(arms, samples, duration) if coverage_passed else None
        with serve(root, common, database, *tokens, startup_timeout=150) as (_, reads, writes):
            for name, index in rollback_samples.items():
                arm = arms[name]
                arm.reads, arm.writes = reads, writes
                result = arm.predict(index, route="forecast")
                assert result == {**baselines[name][index], "revision": arm.revision}, (name, result)
        return {"held": held, "learnedFills": fills, "preservedBaselineResponses": preserved, "roleIsolation": True,
                "rollbackWithSameLedger": True, "coverageGatePassed": coverage_passed,
                "approvedCustomerCases": 0, "load": soak}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--duration", type=float, choices=(120,), default=120)
    parser.add_argument("--control", action="store_true", help="Run the previously qualified load-control scopes")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="rtm-pilot-364-") as directory:
        overall = {"run": 368, **exercise(Path(directory), args.checkpoint, args.weights, args.duration,
                                          held=not args.control)}
    print(json.dumps(overall, indent=2))
