"""Verify scoped binary corrections with independently executed provider receipts."""

import argparse
import json
import secrets
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import monotonic

from rtm_atomic_stage_evidence import AtomicTrial
from rtm_durable_learned_comparison import (
    ABSTAINED,
    comparison,
    paired_forecast,
    same_predictions,
)
from rtm_learned_source_acquisition import seal
from rtm_schema_dual_instruments import MATCHED_WIDTH_PROFILES
from rtm_schema_release import event, serve
from rtm_schema_stage_transitions import declare, providers
from rtm_schema_versioned_execution import initialize
from rtm_versioned_executed_provenance import flip_stage
from test_rtm_service import Client

from rtm_service.ledger import Ledger


def trial_client(port, token, *, timeout):
    return Client(port, token, timeout=max(timeout, 30))


def flip_profile(path, profile):
    with closing(sqlite3.connect(path)) as db, db:
        cursor = db.execute("UPDATE settings SET gate_a = 1 - gate_a WHERE kind = 0 AND profile = ?", (profile,))
        assert cursor.rowcount == 1


def witness(arm, point):
    value = arm.execute_point(point)
    return arm.record("witness", "observe", point=point, rejected=value)


def baseline(arm):
    arm.run_plan()
    probe = next(record for record in reversed(arm.probes) if arm.rows[record["point"]]["bad"])
    original = witness(arm, probe["point"])
    assert original["rejected"] == probe["rejected"]
    points = [index for index, row in enumerate(arm.rows) if row["bad"] and index not in arm.touched]
    assert len(points) >= 12
    predictions = {point: paired_forecast(arm, point) for point in points}
    assert all("probability" in row["learned"] and "probability" in row["reference"] for row in predictions.values())
    commitment = seal(predictions)
    outcomes = {point: arm.execute_point(point) for point in points}
    scores = {name: mean((predictions[point][name]["probability"] - outcome) ** 2 for point, outcome in outcomes.items())
              for name in ("learned", "reference")}
    return {"witness": original, "predictions": predictions, "seal": commitment, "outcomes": outcomes, "brier": scores}


def conflict(arm, path, prior):
    point = prior["witness"]["point"]
    profile = arm.rows[point]["profile"]
    flip_profile(path, profile)
    try:
        disputed = witness(arm, point)
        assert disputed["rejected"] != prior["witness"]["rejected"]
        assert disputed["policy_version"] == prior["witness"]["policy_version"]
    finally:
        flip_profile(path, profile)
    return disputed


def verify_isolation(changed, stable, reports):
    original = stable.ledger.get(stable.name)
    options = [(arm, point) for arm in (changed, stable) for point in reports[arm.name]["predictions"]]

    def read(item):
        arm, point = item
        started = monotonic()
        code, result = comparison(arm, point)
        elapsed = monotonic() - started
        assert code == 200 and result["revision"] == arm.revision
        if arm is changed:
            assert result["learned"] == result["reference"] == ABSTAINED
        else:
            assert result == {**reports[arm.name]["predictions"][point], "revision": arm.revision}
        return elapsed

    with ThreadPoolExecutor(max_workers=8) as work:
        elapsed = sorted(work.map(read, options * 2))
    assert stable.ledger.get(stable.name) == original
    return {"abstentions": 2 * len(reports[changed.name]["predictions"]),
            "unaffectedReads": 2 * len(reports[stable.name]["predictions"]),
            "p95Seconds": elapsed[(95 * len(elapsed) + 99) // 100 - 1], "maxSeconds": elapsed[-1]}


def correction(arm, sibling, report, stable_report):
    target = report["conflict"]
    point = target["point"]
    recovered = arm.execute_point(point)
    fixed = arm.receipts.pop(point)
    assert recovered == report["witness"]["rejected"] and fixed == arm.lookup(fixed["attempt"])
    wrong_point = next(iter(report["predictions"]))
    arm.execute_point(wrong_point)
    misbound = arm.receipts.pop(wrong_point)
    other = next(iter(stable_report["predictions"]))
    sibling.execute_point(other)
    other_scope = sibling.receipts.pop(other)
    body = event(arm.schema, fixed["attempt"], arm.revision, "correct", target=target["event_id"],
                 policy_version=arm.policy, rejected=recovered)
    cases = {"missing": (body, "execution_receipt_required"),
             "wrongInput": ({**body, "event_id": misbound["attempt"], "rejected": misbound["outcome"],
                             "receipt": misbound}, "execution_receipt_conflict"),
             "wrongScope": ({**body, "event_id": other_scope["attempt"], "rejected": other_scope["outcome"],
                             "receipt": other_scope}, "execution_receipt_conflict"),
             "wrongOutcome": ({**body, "rejected": 1 - recovered, "receipt": fixed}, "execution_receipt_conflict"),
             "usedAttempt": ({**body, "event_id": report["witness"]["event_id"], "receipt": report["witness"]["receipt"]},
                             "event_conflict")}
    before = arm.ledger.get(arm.name)
    for rejected, expected in cases.values():
        code, response = arm.request("POST", "events", rejected)
        assert (code, response["error"]) == (409, expected), (code, response, expected)
        assert arm.ledger.get(arm.name) == before
    accepted = arm.record(fixed["attempt"], "correct", target=target["event_id"], rejected=recovered, receipt=fixed)
    assert arm.request("POST", "events", accepted) == (200, {"revision": arm.revision, "replayed": True})
    assert same_predictions(arm, report["predictions"])
    return {"event": accepted, "guards": {name: expected for name, (_, expected) in cases.items()},
            "restored": len(report["predictions"])}


def run(checkpoint, weights, release):
    with TemporaryDirectory(prefix="rtm-binary-correction-") as folder:
        root = Path(folder)
        paths = {name: root / f"{name}.sqlite" for name in ("http", "mcp")}
        for path in paths.values():
            initialize(path, MATCHED_WIDTH_PROFILES)
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        database, manifest = root / "ledger.sqlite", root / "scopes.json"
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(arg for name in paths for arg in ("--versioned-execution-scope", name)))
        with providers(paths) as actual:
            cases = {name: declare(name, transport) for name, transport in actual.items()}
            for definition, _, _ in cases.values():
                definition.update(learned_memory_comparison=True, require_correction_receipts=True)
                definition["instrumentation"]["stage_diagnostics"]["atomic"] = True
            manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
            with serve(root, options, database, viewer, executor, client_factory=trial_client, startup_timeout=180) as (process, read, write):
                ledger = Ledger(database)
                arms = {name: AtomicTrial(read, write, actual[name], cases[name], ledger) for name in paths}
                reports = {name: baseline(arm) for name, arm in arms.items()}
                http, mcp = (arms[name] for name in ("http", "mcp"))
                reports["mcp"]["conflict"] = conflict(mcp, paths["mcp"], reports["mcp"])
                reports["mcp"]["isolation"] = verify_isolation(mcp, http, reports)
                reports["mcp"]["correction"] = correction(mcp, http, reports["mcp"], reports["http"])
                reports["http"]["conflict"] = conflict(http, paths["http"], reports["http"])
                reports["http"]["isolation"] = verify_isolation(http, mcp, reports)
                before_restart = {name: ledger.get(name) for name in paths}
                process.kill()
                assert process.wait(timeout=20) < 0
            with serve(root, options, database, viewer, executor, client_factory=trial_client, startup_timeout=180) as (_, read, write):
                for name, arm in arms.items():
                    arm.reads, arm.writes = read, write
                    assert ledger.get(name) == before_restart[name]
                restarted = verify_isolation(http, mcp, reports)
                accepted = reports["mcp"]["correction"]["event"]
                assert mcp.request("POST", "events", accepted) == (200, {"revision": mcp.revision, "replayed": True})
                reports["http"]["correction"] = correction(http, mcp, reports["http"], reports["mcp"])
                old_correction = reports["http"]["correction"]["event"]
                old_policy = http.policy
                flip_stage(paths["http"])
                http.activate_current_policy()
                revised = {**old_correction, "event_id": "f" * 64, "expected_revision": http.revision}
                for version, error in ((old_policy, "evidence_policy_version_conflict"), (http.policy, "execution_receipt_conflict")):
                    code, response = http.request("POST", "events", {**revised, "policy_version": version})
                    assert (code, response["error"]) == (409, error), response
                for point in reports["http"]["predictions"]:
                    for policy in (old_policy, http.policy):
                        code, result = comparison(http, point, policy=policy)
                        assert code == 200 and result["learned"] == result["reference"] == ABSTAINED
                assert same_predictions(mcp, reports["mcp"]["predictions"])
        audited = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema", "--db", database, *common],
                                                      timeout=180))
        assert audited == {name: arm.revision for name, arm in arms.items()}
        deltas = [row["brier"]["reference"] - row["brier"]["learned"] for row in reports.values()]
        return {"run": 526, "release": release, "adoptCorrectionContract": True,
                "adoptForDecisions": mean(deltas) >= .01 and min(deltas) >= -.005,
                "reports": reports, "restartIsolation": restarted, "oldPolicyCorrectionsRejected": 2, "audit": audited}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint.resolve(), args.weights.resolve(), args.release_commit), indent=2, sort_keys=True))
