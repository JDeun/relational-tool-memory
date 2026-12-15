"""Capture the deployed learned-vs-hypothesis comparison before native execution."""

import argparse
import json
import secrets
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from rtm_durable_learned_comparison import paired_forecast
from rtm_field_readiness import PAIRED_UTILITY, evaluate
from rtm_field_readiness_fixture import POLICY
from rtm_schema_dual_instruments import MATCHED_WIDTH_PROFILES
from rtm_schema_release import API, serve
from rtm_schema_stage_transitions import declare
from rtm_schema_versioned_execution import (
    VersionedCaptureTrial,
    attempt_id,
    count,
    initialize,
)
from rtm_signed_stage_evidence import SignedTrial, providers, signing_keys
from rtm_versioned_executed_provenance import flip_stage
from test_rtm_service import Client

from rtm_service.ledger import Ledger
from rtm_service.shadow import LEARNED_RECEIPT_COMPARISON, export
from rtm_service.versioned_execution import execute_versioned, recover_versioned


def envelope(arm, index, attempt, *, version=None):
    return {"event": attempt, "policy_version": version or arm.policy, "forecast": arm.query(index)}


def replay(capture, arm, request):
    client = Client(arm.writes.port, capture.predictor)
    code, evidence = client.request("POST", f"{API}/{arm.name}/shadow-forecast", request)
    assert code == 200 and evidence["replayed"], (code, evidence)
    return evidence


def prospective(arm, index, capture, provider_db):
    comparison = paired_forecast(arm, index)
    attempt = attempt_id("rtm-588-prospective", arm.name, index)
    query = {key: value for key, value in arm.query(index).items() if key != "measurements"}
    request = envelope(arm, index, attempt)

    def forecast(wire):
        assert wire == {"attempt": attempt, "policy_version": request["policy_version"], "forecast": request["forecast"]}
        assert count(provider_db, attempt) == 0
        decision = capture.forecast(arm, wire)
        assert count(provider_db, attempt) == 0
        reference = {key: value for key, value in comparison["reference"].items() if key in ("status", "probability")}
        assert decision == {"attempt": attempt, "policy_version": arm.policy, "revision": arm.revision, **reference}, decision
        stored = replay(capture, arm, request)
        assert stored["probability"] == comparison["learned"].get("probability")
        assert stored["reference_probability"] == comparison["reference"].get("probability")
        assert stored["pair"]["revision"] == arm.revision
        return decision

    def run(request, version, selected):
        capture.dispatch(arm, version, selected)
        return arm.conditional(request, version, selected)

    result = execute_versioned(query, attempt, snapshot=arm.snapshot, forecast=forecast, execute=run, evidence_scope=arm.name)
    assert result["status"] == "completed" and count(provider_db, attempt) == 1
    confirmed = recover_versioned(attempt, arm.policy, lookup=arm.lookup, query=query, evidence_scope=arm.name)
    assert confirmed == {key: value for key, value in result.items() if key != "forecast"}
    capture.outcome(arm, result)
    return {"request": request, "sealed": replay(capture, arm, request), "outcome": result["outcome"],
            "candidate": comparison["learned"].get("probability"), "reference": comparison["reference"].get("probability")}


def prepared(arm):
    arm.run_plan()
    probe = arm.probes[-1]
    result = arm.execute_point(probe["point"])
    assert result == probe["rejected"]
    arm.record(f"independent-witness-{arm.revision}", "observe", point=probe["point"], rejected=result)
    return probe


def run(checkpoint, weights, axis_weights, release, output):
    axis_digest = sha256(axis_weights.read_bytes()).hexdigest()
    with TemporaryDirectory(prefix="rtm-learned-receipt-capture-") as folder:
        root = Path(folder)
        paths = {name: root / f"{name}.sqlite" for name in ("http", "mcp")}
        for path in paths.values():
            initialize(path, MATCHED_WIDTH_PROFILES)
        keys, public = signing_keys(root, True)
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        capture = VersionedCaptureTrial(root, release, paths, dispatch=True, comparison=LEARNED_RECEIPT_COMPARISON)
        database, manifest = root / "ledger.sqlite", root / "scopes.json"
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--axis-memory-weights",
                  str(axis_weights), "--schema-manifest", str(manifest))
        options = (*common, "--shadow-config", str(capture.config),
                   *(arg for name in paths for arg in ("--versioned-execution-scope", name)))
        with providers(paths, keys) as tools:
            cases = {name: declare(name, transport) for name, transport in tools.items()}
            for name, (case, _, _) in cases.items():
                case.update(learned_memory_comparison=True, learned_axis_memory_sha256=axis_digest)
                case["instrumentation"]["stage_diagnostics"].update(atomic=True, signing_public_key=public[name])
            manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
            with serve(root, options, database, viewer, executor, startup_timeout=180) as (process, reader, writer):
                ledger = Ledger(database)
                arms = {name: SignedTrial(reader, writer, tools[name], cases[name], ledger) for name in paths}
                probes = {name: prepared(arm) for name, arm in arms.items()}
                cohorts, revisions, new_attempts = {}, {}, {}
                for name, arm in arms.items():
                    indices = [point for point, row in enumerate(arm.rows) if row["bad"] and point not in arm.touched]
                    assert len(indices) == 20
                    reports = {index: prospective(arm, index, capture, paths[name]) for index in indices}
                    probe = probes[name]
                    arm.record("deliberate-misrecord", "correct", target=probe["event_id"], rejected=1 - probe["rejected"])
                    index = indices[0]
                    invalid = paired_forecast(arm, index)
                    assert invalid["learned"]["status"] == invalid["reference"]["status"] == "abstained"
                    value = arm.execute_point(probe["point"])
                    assert value == probe["rejected"]
                    arm.record("independent-correction", "correct", target=probe["event_id"], rejected=value)
                    after = paired_forecast(arm, index)
                    original = reports[index]
                    assert after["revision"] > original["sealed"]["revision"]
                    assert after["learned"]["probability"] == original["candidate"]
                    assert after["reference"]["probability"] == original["reference"]
                    assert replay(capture, arm, original["request"]) == original["sealed"]
                    update = envelope(arm, index, attempt_id("rtm-588-corrected", name))
                    capture.forecast(arm, {"attempt": update["event"], "policy_version": update["policy_version"],
                                           "forecast": update["forecast"]})
                    updated = replay(capture, arm, update)
                    assert updated["revision"] == after["revision"] and updated["probability"] == original["candidate"]
                    new_attempts[name] = (update, updated)
                    revisions[name] = {"prospective": original["sealed"]["revision"], "contradiction": invalid["revision"],
                                       "corrected": after["revision"]}
                    cohorts[name] = reports
                process.kill()
                assert process.wait(timeout=20) < 0

            with serve(root, options, database, viewer, executor, startup_timeout=180) as (_, reader, writer):
                for name, arm in arms.items():
                    arm.reads, arm.writes = reader, writer
                    for row in cohorts[name].values():
                        request, stored = row["request"], row["sealed"]
                        assert replay(capture, arm, request) == stored
                        grant = {"event": request["event"], "policy_version": request["policy_version"]}
                        assert arm.request("POST", "shadow-dispatch", grant) == (200, {"granted": False})
                        assert count(paths[name], request["event"]) == 1
                    update, stored = new_attempts[name]
                    assert replay(capture, arm, update) == stored
                flip_stage(paths["http"])
                old = arms["http"].policy
                arms["http"].activate_current_policy()
                arm = arms["http"]
                stale = envelope(arm, next(iter(cohorts["http"])), attempt_id("rtm-588-stale"), version=old)
                decision = capture.forecast(arm, {"attempt": stale["event"], "policy_version": old, "forecast": stale["forecast"]})
                assert decision["status"] == "abstained" and count(paths["http"], stale["event"]) == 0
        audited = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema", "--db", database, *common],
                                                      timeout=180))
        assert audited == {name: arm.revision for name, arm in arms.items()}
        metadata = export(root / "shadow.sqlite3", output)
        policy = {**POLICY, "minimum_cases": 40, "minimum_labels_per_scope": 20, "minimum_window_seconds": 1,
                  "minimum_brier_gain": .01, "maximum_scope_brier_regression": .005,
                  PAIRED_UTILITY: {"minimum_paired_label_rate": .95, "minimum_paired_labels_per_scope": 20}}
        with output.open("rb") as traces:
            report = evaluate(traces, policy)
        assert metadata["cases"] == report["cases"] == 43 and metadata["labeled"] == report["labeled"] == 40
        assert report["executionResponses"] == {"completed": 40, "pending": 3}
        scores = {name: {key: mean((row[key] - row["outcome"]) ** 2 for row in group.values())
                         for key in ("candidate", "reference")} for name, group in cohorts.items()}
        return {"run": 588, "release": release, "scopeRevisions": revisions, "audit": audited, "scopes": scores,
                "traceMetadata": metadata, "scorePolicy": policy, "scoring": report,
                "axisWeightsSha256": axis_digest, "restartReplayed": 42, "restartDuplicateGrants": 0, "staleAbstained": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--axis-weights", type=Path, required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--trace", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint.resolve(), args.weights.resolve(), args.axis_weights.resolve(), args.release,
                         args.trace.resolve()), indent=2, sort_keys=True))
