"""Replay exact conversation drafts under a changed policy and audit a crash restart."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory

from rtm_schema_release import API, append, event, serve
from rtm_service.ledger import Ledger
from rtm_service.versioned_execution import execute_versioned
from rtm_workflow_payload_release import PLATFORM_PROBABILITY_TOLERANCE
from rtm_workflow_payload_transports import TOKENS, mcp, openapi, request_payload
from rtm_workflow_regional_policy import RegionalArm, SITES, attempt, workflow_manifest


def capture_queries(rows, arms):
    data = dict.fromkeys(arms)
    contract = sha256(workflow_manifest(arms)).hexdigest()
    for name, arm in arms.items():
        chosen = []
        for row in rows:
            if row["provider"] != name:
                continue
            draft = row["draft"]
            expected = arm.query(request_payload(name, row["copies"], row["lane"], site=row["site"]))
            assert draft["scope"] == name and draft["contract_sha256"] == contract and draft["forecast"] == expected
            chosen.append(row)
        assert len(chosen) == 12 and len({(row["site"], row["lane"], row["copies"]) for row in chosen}) == len(chosen)
        data[name] = chosen
    return data


def forecasts(writer, arm, rows):
    before = arm.hooks["count"]()
    results = [arm.forecast_only(writer, row["draft"]["forecast"], f"persisted-{i}") for i, row in enumerate(rows)]
    assert arm.hooks["count"]() == before
    return results


def replay_scope(writer, arm, rows):
    old_probes = arm.learn(writer)
    arm.correct(writer, old_probes)
    previous = []
    for i, row in enumerate(rows):
        query = row["draft"]["forecast"]
        recorded = arm.preview(writer, query, f"old-replay-{i}")
        probability = recorded["forecast"]["probability"]
        difference = abs(probability - row["probability"])
        assert difference <= PLATFORM_PROBABILITY_TOLERANCE and recorded["outcome"] == row["actual"]
        assert int(probability >= .5) == recorded["outcome"]
        previous.append({"probability": probability, "referenceProbability": row["probability"], "difference": difference})

    def switch_after_forecast(envelope):
        decision = arm.forecast(writer, envelope)
        assert decision["status"] == "predicted" and arm.hooks["switch"]() == {"switched": True}
        return decision

    query = rows[0]["draft"]["forecast"]
    old_version = arm.version
    before = arm.hooks["count"]()
    conflict = execute_versioned(query, attempt(arm.name, "between-predict-and-execute"), snapshot=arm.snapshot,
        forecast=switch_after_forecast,
        execute=lambda body, version, key: arm.hooks["execute"](body["payload"], version, key),
        evidence_scope=arm.name if arm.guarded else None)
    assert conflict["status"] == "policy_changed" and "forecast" not in conflict and arm.hooks["count"]() == before
    assert all(row["status"] == "abstained" for row in forecasts(writer, arm, rows))

    arm.version = arm.snapshot(query)["policy_version"]
    assert arm.version != old_version
    arm.instruments.clear()
    arm.evidence.clear()
    arm.record(writer, "policy_epoch", "lane-switch-epoch")
    for site in SITES:
        for lane in TOKENS:
            index = arm.points.index((site, lane, 5))
            arm.collect(writer, index, "observe", f"lane-switch-{site}-{lane}")
    probes = arm.refine(writer, "lane-switch")
    print(f"{arm.name}: new instruments {arm.instruments}, new probes {len(probes)}", file=sys.stderr, flush=True)
    switched = []
    for i, row in enumerate(rows):
        result = arm.preview(writer, row["draft"]["forecast"], f"new-replay-{i}")
        expected = 1 - row["actual"] if row["capacityOnly"] else 0
        probability = result["forecast"].get("probability")
        assert result["outcome"] == expected and probability is not None and int(probability >= .5) == expected, (row, result)
        switched.append({"site": row["site"], "lane": row["lane"], "copies": row["copies"], "before": row["actual"],
                         "after": result["outcome"], "probability": probability})
    return {"oldVersion": old_version, "newVersion": arm.version, "oldForecasts": previous,
            "conflict": conflict["status"], "guardedForecasts": len(rows), "changedOutcomes": sum(row["before"] != row["after"] for row in switched),
            "newInstruments": arm.instruments, "newEvidence": arm.evidence, "newProbeCount": len(probes), "after": switched}


def legacy_control(writer, arm):
    name = "legacy"
    payload = arm.payloads[0]
    version = arm.hooks["snapshot"](payload)["policy_version"]
    append(writer, name, event(arm.schema, "legacy-epoch", 0, "policy_epoch", policy_version=version))
    result = arm.hooks["execute"](payload, version, attempt(name, "legacy-observation"))
    assert result["status"] == "completed"
    append(writer, name, event(arm.schema, "legacy-observation", 1, "observe",
                               point=0, rejected=result["outcome"], policy_version=version))

    def read(client):
        envelope = {"attempt": attempt(name, "legacy-read"), "policy_version": version, "forecast": arm.query(payload)}
        code, forecast = client.request("POST", f"{API}/{name}/versioned-forecast", envelope)
        assert code == 200 and forecast["revision"] == 2 and forecast["status"] == "predicted"
        assert int(forecast["probability"] >= .5) == result["outcome"]
        return forecast

    return read


def inspect_receipts(database, arms):
    ledger = Ledger(database)
    counts = {}
    for name in arms:
        scope = ledger.initial(name)
        assert scope["require_versioned_measurements"] and scope["execution_grid_sha256"]
        executions, readings = 0, 0
        for saved in ledger.history(name, 0, 128):
            entry = saved["event"]
            if entry["type"] in ("observe", "probe"):
                proof = entry["receipt"]
                assert proof["scope"] == name and proof["attempt"] == entry["event_id"]
                assert proof["policy_version"] == entry["policy_version"] and proof["outcome"] == entry["rejected"]
                executions += 1
            elif entry["type"] == "measure":
                batch = entry["readings"]
                assert len(batch) == len(arms[name].payloads)
                assert all(sample["policy_version"] == entry["policy_version"] for sample in batch)
                readings += len(batch)
        assert executions and readings
        counts[name] = {"verifiedExecutions": executions, "versionedReadings": readings}
    legacy = ledger.initial("legacy")
    assert "require_versioned_measurements" not in legacy and "execution_grid_sha256" not in legacy
    assert "receipt" not in ledger.history("legacy", 1, 1)[0]["event"]
    return counts


def run(checkpoint, weights, evidence, *, guarded=False):
    raw = evidence.read_bytes()
    report = json.loads(raw)
    assert report["run"] == 436 and report["accepted"] and report["held"] == 24
    with (TemporaryDirectory(prefix="rtm-regional-policy-replay-") as folder,
          openapi(regional=True, execution_receipts=guarded) as http, mcp(regional=True, execution_receipts=guarded) as rpc):
        root = Path(folder)
        arms = {name: RegionalArm(name, *tool, guarded=guarded) for name, tool in (("openapi", http), ("mcp", rpc))}
        cases = capture_queries(report["cases"], arms)
        manifest = root / "scopes.json"
        scopes = [arm.manifest() for arm in arms.values()]
        if guarded:
            legacy = {key: value for key, value in scopes[0].items()
                      if key not in ("require_versioned_measurements", "require_execution_receipts")}
            scopes.append({**legacy, "name": "legacy"})
        manifest.write_text(json.dumps({"scopes": scopes}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        common = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", manifest)
        options = (*common, *(part for scope in scopes for part in ("--versioned-execution-scope", scope["name"])))
        database = root / "workflow.sqlite3"
        outputs, saved = {}, {}
        with serve(root, options, database, viewer, executor, startup_timeout=180) as (process, _, writer):
            writer.timeout = 60
            if guarded:
                legacy_read = legacy_control(writer, arms["openapi"])
                legacy_before = legacy_read(writer)
            for name, arm in arms.items():
                outputs[name] = replay_scope(writer, arm, cases[name])
                saved[name] = forecasts(writer, arm, cases[name])
            process.kill()
            assert process.wait(timeout=20) < 0
        with serve(root, options, database, viewer, executor, startup_timeout=180) as (_, _, writer):
            assert {name: forecasts(writer, arm, cases[name]) for name, arm in arms.items()} == saved
            if guarded:
                assert legacy_read(writer) == legacy_before
        audit = subprocess.run((sys.executable, "-m", "rtm_service", "audit-schema", "--db", database, *common),
                               capture_output=True, text=True, check=True, timeout=180)
        audit_result = json.loads(audit.stdout)
        revisions = {name: arm.revision for name, arm in arms.items()}
        if guarded:
            revisions["legacy"] = 2
            provenance = inspect_receipts(database, arms)
        assert audit_result == revisions, audit_result
    changed = sum(row["changedOutcomes"] for row in outputs.values())
    return {"run": 442 if guarded else 437, "accepted": changed == 20, "inputReportSha256": sha256(raw).hexdigest(),
            "replayedDrafts": sum(len(rows) for rows in cases.values()), "policyRacesBlocked": len(arms),
            "changedOutcomes": changed, "maximumProbabilityDifference": max(row["difference"] for provider in outputs.values()
                                                                               for row in provider["oldForecasts"]),
            "exactRestartReplay": True, "auditRevisions": audit_result, "providers": outputs, "approvedCustomerCases": 0,
            **({"evidenceBindings": provenance, "legacyControlRetained": True} if guarded else {})}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--guarded", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.evidence, guarded=args.guarded), indent=2))
