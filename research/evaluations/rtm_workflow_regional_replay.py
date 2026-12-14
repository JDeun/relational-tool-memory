"""Replay exact conversation drafts under a changed policy and audit a crash restart."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory

from rtm_schema_release import serve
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
        execute=lambda body, version, key: arm.hooks["execute"](body["payload"], version, key))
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


def run(checkpoint, weights, evidence):
    raw = evidence.read_bytes()
    report = json.loads(raw)
    assert report["run"] == 436 and report["accepted"] and report["held"] == 24
    with TemporaryDirectory(prefix="rtm-regional-policy-replay-") as folder, openapi(regional=True) as http, mcp(regional=True) as rpc:
        root = Path(folder)
        arms = {name: RegionalArm(name, *tool) for name, tool in (("openapi", http), ("mcp", rpc))}
        cases = capture_queries(report["cases"], arms)
        manifest = root / "scopes.json"
        manifest.write_text(json.dumps({"scopes": [arm.manifest() for arm in arms.values()]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        common = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", manifest)
        options = (*common, *(part for name in arms for part in ("--versioned-execution-scope", name)))
        database = root / "workflow.sqlite3"
        outputs, saved = {}, {}
        with serve(root, options, database, viewer, executor, startup_timeout=180) as (process, _, writer):
            writer.timeout = 60
            for name, arm in arms.items():
                outputs[name] = replay_scope(writer, arm, cases[name])
                saved[name] = forecasts(writer, arm, cases[name])
            process.kill()
            assert process.wait(timeout=20) < 0
        with serve(root, options, database, viewer, executor, startup_timeout=180) as (_, _, writer):
            assert {name: forecasts(writer, arm, cases[name]) for name, arm in arms.items()} == saved
        audit = subprocess.run((sys.executable, "-m", "rtm_service", "audit-schema", "--db", database, *common),
                               capture_output=True, text=True, check=True, timeout=180)
        audit_result = json.loads(audit.stdout)
        assert audit_result == {name: arm.revision for name, arm in arms.items()}, audit_result
    changed = sum(row["changedOutcomes"] for row in outputs.values())
    return {"run": 437, "accepted": changed == 20, "inputReportSha256": sha256(raw).hexdigest(),
            "replayedDrafts": sum(len(rows) for rows in cases.values()), "policyRacesBlocked": len(arms),
            "changedOutcomes": changed, "maximumProbabilityDifference": max(row["difference"] for provider in outputs.values()
                                                                               for row in provider["oldForecasts"]),
            "exactRestartReplay": True, "auditRevisions": audit_result, "providers": outputs, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.evidence), indent=2))
