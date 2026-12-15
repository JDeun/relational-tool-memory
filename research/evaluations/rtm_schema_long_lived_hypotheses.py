"""Replay actual learned predictions while repeated tool evidence accumulates."""

import argparse
from contextlib import ExitStack, closing
import json
from pathlib import Path
import secrets
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from rtm_field_readiness import quantiles
from rtm_schema_dual_instruments import PROFILES, ScopeTrial, declaration, mcp_tool, openapi_tool
from rtm_schema_release import serve
from rtm_unlogged_conditions import brier


def check_scope(arm, candidate, revision_reads):
    arm.run_plan()
    held = sorted(set(range(len(arm.rows))) - arm.touched)
    assert len(held) >= 12 and all("probability" in arm.predict(index) for index in held)
    start = {index: arm.predict(index) for index in held}
    initial_evidence = len(arm.touched)
    previous = len(arm.touched)
    seed = min(arm.touched)
    last = None
    reference_outcome = arm.actuals[seed]
    checkpoints = {}
    for count in (256, 257, 640) if candidate else (256, 257):
        for index in range(previous, count):
            actual = arm.execute_point(seed)
            assert actual == reference_outcome
            last = arm.record(f"repeat-{index}", "observe", point=seed, rejected=actual)
        previous = count
        tick = perf_counter()
        first = arm.predict(held[0])
        first_ms = (perf_counter() - tick) * 1000
        values = {held[0]: first, **{index: arm.predict(index) for index in held[1:]}}
        expected = {index: {**value, "revision": arm.revision} for index, value in start.items()}
        if candidate or count == 256:
            assert values == expected, (arm.name, count, values)
        else:
            assert all(value["status"] == "abstained" for value in values.values()), values
        checkpoints[count] = {"covered": sum("probability" in item for item in values.values()),
                              "firstForecastMs": first_ms, "matchesBeforeRepeats": values == expected}

    recovered = False
    if candidate:
        assert last is not None
        arm.record("wrong-repeat", "correct", target=last["event_id"], rejected=1-reference_outcome)
        assert all(arm.predict(index)["status"] == "abstained" for index in held)
        repeat = arm.execute_point(seed)
        assert repeat == reference_outcome
        arm.record("restore-repeat", "correct", target=last["event_id"], rejected=repeat)
        recovered = True
    saved = {index: arm.predict(index) for index in held}
    if candidate:
        assert saved == {index: {**value, "revision": arm.revision} for index, value in start.items()}
    after_write = []
    for index in range(revision_reads):
        repeat = arm.execute_point(seed)
        assert repeat == reference_outcome
        arm.record(f"timed-repeat-{index}", "observe", point=seed, rejected=repeat)
        started = perf_counter()
        first = arm.predict(held[0])
        after_write.append((perf_counter() - started) * 1000)
        assert first == {**saved[held[0]], "revision": arm.revision}
    if after_write:
        saved = {index: {**value, "revision": arm.revision} for index, value in saved.items()}
    ticks = []
    for index in (held * 3)[:48]:
        then = perf_counter()
        assert arm.predict(index) == saved[index]
        ticks.append((perf_counter() - then) * 1000)
    expected = [arm.execute_point(index) for index in held]
    probabilities = [value.get("probability") for value in saved.values()]
    wrong = sum(p is not None and int(p >= .5) != outcome for p, outcome in zip(probabilities, expected, strict=True))
    assert wrong == 0
    timing = {"firstAfterWriteP95Ms": quantiles(after_write)[0], "firstAfterWriteCount": len(after_write)} if after_write else {}
    return {"initialEvidence": initial_evidence, "held": brier(probabilities, expected), "incorrect": wrong,
            "checkpoints": checkpoints, "p95Ms": quantiles(ticks)[0],
            "correctedMostRecentAndRestored": recovered, **timing}, saved


def run(checkpoint, weights, commit, candidate, revision_reads=0):
    with TemporaryDirectory(prefix="rtm-learned-retention-") as directory, ExitStack() as stack:
        root = Path(directory)
        provider = root / "tool.sqlite3"
        with closing(sqlite3.connect(provider)) as db:
            db.execute("CREATE TABLE settings(kind INTEGER, profile TEXT, gate_a INTEGER, gate_b INTEGER)")
            db.executemany("INSERT INTO settings VALUES (0, ?, ?, ?)",
                           ((profile, i // 2, i % 2) for i, profile in enumerate(PROFILES)))
            db.commit()
        tools = {"http": stack.enter_context(openapi_tool(provider)), "mcp": stack.enter_context(mcp_tool(provider))}
        cases = {name: declaration(name, tool, 0) for name, tool in tools.items()}
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
        viewer, executor = secrets.token_hex(32), secrets.token_hex(32)
        for name, token in (("viewer", viewer), ("executor", executor)):
            (root / name).write_text(token)
            (root / name).chmod(0o600)
        database = root / "ledger.sqlite3"
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        reports, expected = {}, {}
        with serve(root, common, database, viewer, executor, startup_timeout=180) as (process, read, write):
            arms = {name: ScopeTrial(read, write, tool, cases[name], independent=True) for name, tool in tools.items()}
            for name, arm in arms.items():
                reports[name], expected[name] = check_scope(arm, candidate, revision_reads)
            process.kill()
            assert process.wait(timeout=20) < 0
        with serve(root, common, database, viewer, executor, startup_timeout=180) as (_, _, write):
            for name, arm in arms.items():
                arm.writes = write
                assert {index: arm.predict(index) for index in expected[name]} == expected[name]
        audit = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema",
                                                    "--db", database, *common], timeout=180))
        assert audit == {name: arm.revision for name, arm in arms.items()}, audit

    accepted = candidate and all(report["p95Ms"] <= 40 and report["incorrect"] == 0 for report in reports.values())
    return {"run": 458 if revision_reads else 456 if candidate else 455,
            "releaseCommit": commit, "accepted": accepted, "scopes": reports,
            "audit": audit, "restartExact": True, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--revision-reads", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.revision_reads <= 100 or (args.revision_reads and not args.candidate):
        parser.error("Timed revision reads require retained evidence and up to 100 iterations.")
    print(json.dumps(run(args.checkpoint, args.weights, args.release_commit, args.candidate, args.revision_reads),
                     indent=2, sort_keys=True))
