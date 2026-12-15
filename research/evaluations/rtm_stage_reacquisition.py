"""Check stage evidence withdrawal, provider re-execution and semantic journal audit."""

import argparse
import json
import secrets
import sqlite3
import subprocess
import sys
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from rtm_schema_dual_instruments import MATCHED_WIDTH_PROFILES
from rtm_schema_release import serve
from rtm_schema_stage_transitions import TransitionTrial, declare, held_trial, providers
from rtm_schema_versioned_execution import initialize

from rtm_service.ledger import Ledger, canonical


def reject_tampered_diagnostic(original, altered, event, audit):
    with closing(sqlite3.connect(original)) as source, closing(sqlite3.connect(altered)) as copy:
        source.backup(copy)
        event_id = event["event_id"]
        data, = copy.execute("SELECT payload FROM events WHERE name = ? AND event_id = ?", ("http", event_id)).fetchone()
        packet = json.loads(data)
        readings = packet["stage_readings"]
        readings[0]["receipt"]["request_sha256"] = readings[1]["receipt"]["request_sha256"]
        changed = canonical(packet)
        copy.execute("UPDATE events SET payload = ?, digest = ? WHERE name = ? AND event_id = ?",
                     (changed, sha256(changed.encode()).hexdigest(), "http", event_id))
        copy.commit()
        assert copy.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    result = subprocess.run([*audit, "--db", altered], capture_output=True, text=True, timeout=180, check=False)
    assert result.returncode and "stage_receipt_conflict" in result.stderr, result.stderr


def run(checkpoint, weights, commit):
    with TemporaryDirectory(prefix="rtm-stage-reacquisition-") as folder:
        root = Path(folder)
        paths = {name: root / f"{name}.sqlite" for name in ("http", "mcp")}
        for path in paths.values():
            initialize(path, MATCHED_WIDTH_PROFILES)
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        database, manifest = root / "ledger.sqlite", root / "scopes.json"
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(piece for name in paths for piece in ("--versioned-execution-scope", name)))
        with providers(paths) as actual:
            cases = {name: declare(name, transport) for name, transport in actual.items()}
            manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
            with serve(root, options, database, viewer, executor, startup_timeout=180) as (process, read, write):
                ledger = Ledger(database)
                arms = {name: TransitionTrial(read, write, actual[name], cases[name], ledger) for name in paths}
                forecasts = {name: held_trial(arm)[1] for name, arm in arms.items()}
                arm = arms["http"]
                withdrawn = next(iter(arm.measured))
                prior = next(event for event in arm.measurement_events if event["instrument"] == withdrawn)
                queries = {point: {**arm.query(point), "policy_version": arm.policy} for point in forecasts["http"]}
                stable = ledger.get("mcp")
                arm.record("withdraw-stage", "unmeasure", instrument=withdrawn)
                arm.measured.pop(withdrawn)
                after_withdrawal = ledger.get("http")
                assert withdrawn not in after_withdrawal[1]["measured"]
                assert arm.request("POST", "events", prior)[0] == 200
                expired = {**prior, "expected_revision": arm.revision, "event_id": "expired-withdrawn-plan"}
                assert arm.request("POST", "events", expired)[0] == 409
                for point, query in queries.items():
                    assert arm.request("POST", "hypothesis-forecast", query)[1]["status"] == "abstained"
                    assert arm.predict(point)["status"] == "abstained"
                assert ledger.get("http") == after_withdrawal and ledger.get("mcp") == stable
                started = arm.stage_calls
                process.kill()
                assert process.wait(timeout=20) < 0

        with providers(paths) as reopened, serve(root, options, database, viewer, executor, startup_timeout=180) as (_, read, write):
            for trial in arms.values():
                trial.reads, trial.writes = read, write
            assert ledger.get("http") == after_withdrawal
            assert all(arm.predict(point)["status"] == "abstained" for point in queries)
            assert ledger.get("mcp") == stable
            arm.provider_snapshot = reopened["http"][1]
            arm.lookup, arm.execute_stage = reopened["http"][3:5]
            arm.stage_packets.clear()
            arm.acquire(verify_stale=True)
            refreshed = arm.measurement_events[-1]
            assert refreshed["instrument"] == withdrawn
            before, after = [{row["receipt"]["attempt"] for row in event["stage_readings"]} for event in (prior, refreshed)]
            assert not before.intersection(after) and arm.stage_calls - started == len(arm.rows)
            assert {point: arm.predict(point) for point in queries} == {
                point: {**prediction, "revision": arm.revision} for point, prediction in forecasts["http"].items()}
            assert {point: arms["mcp"].predict(point) for point in forecasts["mcp"]} == forecasts["mcp"]
            assert ledger.get("mcp") == stable

        audit = (sys.executable, "-m", "rtm_service", "audit-schema", *common)
        audited = json.loads(subprocess.check_output([*audit, "--db", database], timeout=180))
        assert audited == {name: arm.revision for name, arm in arms.items()}
        reject_tampered_diagnostic(database, root / "altered.sqlite", prior, audit)
        return {"run": 501, "releaseCommit": commit, "accepted": True, "withdrawnChannel": withdrawn,
                "heldCoverage": {name: len(predictions) for name, predictions in forecasts.items()},
                "oldAttempts": len(before), "newAttempts": len(after), "oldValueAbstainedAfterRestart": True,
                "oldPlanRejected": True, "retriedOldEventDidNotReapply": True, "providerReacquisitionRestored": True,
                "siblingPreserved": True, "alteredPacketRejectedAfterRehash": True, "audit": audited}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.release_commit), indent=2, sort_keys=True))
