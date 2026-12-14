"""Check the evidence journal when a provider changes policy within an instrument plan."""

import argparse
import json
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory

from rtm_schema_release import event, serve
from rtm_service.ledger import Ledger
from rtm_service.versioned_execution import collect_versioned_measurement
from rtm_workflow_payload_transports import mcp, openapi
from rtm_workflow_regional_policy import RegionalArm, SITES


def open_plan(arm, writer, label, *, amount=5):
    arm.record(writer, "policy_epoch", f"{label}-policy")
    affected = "amber" if arm.name == "openapi" else "slate"
    for site in SITES:
        arm.collect(writer, arm.points.index((site, affected, amount)), "observe", f"{label}-{site}")
    plan = arm.plan(writer, "instrument-plan")
    assert plan["instrument"] == "capacity", plan
    return plan


def baseline(arm, writer, ledger):
    plan = open_plan(arm, writer, "race-baseline")
    values, versions = [], []
    for index, payload in enumerate(arm.payloads):
        if index == plan["point_count"] // 2:
            assert arm.hooks["configure"](7, False) == {"configured": True}
        observed = arm.hooks["snapshot"](payload)
        values.append(observed["measurements"]["capacity"])
        versions.append(observed["policy_version"])
    assert versions[0] == arm.version and versions[-1] != arm.version and len(set(versions)) == 2
    submission = event(arm.schema, "race-mixed-vector", arm.revision, "measure", instrument="capacity",
                       values=values, plan_sha256=plan["plan_sha256"], policy_version=arm.version)
    status, response = writer.request("POST", arm.route + "/events", submission)
    revision, snapshot = ledger.get(arm.name)
    assert status == 201 and revision == arm.revision + 1 and snapshot["measured"]["capacity"] == values, response
    assert snapshot["policy_versions"][-1] == arm.version
    return {"provider": arm.name, "plannedVersion": arm.version, "secondProviderVersion": versions[-1],
            "changedSamples": sum(version != arm.version for version in versions), "totalSamples": len(values),
            "acceptedMixedSamples": True, "httpStatus": status, "storedRevision": revision,
            "sampleValues": values, "providerVersions": versions}


def guarded(arm, writer, ledger):
    plan = open_plan(arm, writer, "race-guarded")
    previous = ledger.get(arm.name)
    seen = []

    def read(instrument, point):
        state = arm.hooks["snapshot"](arm.payloads[point])
        return {"point": point, "policy_version": state["policy_version"], "value": state["measurements"][instrument]}

    def race(instrument, point):
        if point == plan["point_count"] // 2:
            assert arm.hooks["configure"](7, False) == {"configured": True}
        reading = read(instrument, point)
        seen.append(reading)
        return reading

    ticket = {"revision": arm.revision, "policy_version": arm.version, "plan": plan}
    failure = collect_versioned_measurement(ticket, read=race)
    assert failure["status"] == "policy_changed" and "readings" not in failure
    assert failure["policy_version"] != arm.version and len(seen) == plan["point_count"]//2+1
    all_samples = [*seen, *(read("capacity", point) for point in range(len(seen), plan["point_count"]))]
    base = event(arm.schema, "race-legacy-vector", arm.revision, "measure", instrument="capacity",
                 plan_sha256=plan["plan_sha256"], policy_version=arm.version)
    for key, variant, status, error in (
        ("values", [item["value"] for item in all_samples], 409, "versioned_readings_required"),
        ("readings", all_samples, 409, "measurement_policy_changed"),
        ("readings", [all_samples[1], all_samples[0], *all_samples[2:]], 422, "invalid_input"),
        ("readings", all_samples[:len(seen)-1], 422, "invalid_evidence"),
    ):
        code, reply = writer.request("POST", arm.route + "/events", {**base, key: variant})
        assert (code, reply["error"]) == (status, error), (code, reply, error)
        assert ledger.get(arm.name) == previous

    arm.version = failure["policy_version"]
    new_plan = open_plan(arm, writer, "race-fresh", amount=7)
    receipt = collect_versioned_measurement({"revision": arm.revision, "policy_version": arm.version, "plan": new_plan}, read=read)
    assert receipt.pop("status") == "completed"
    entry = event(arm.schema, "race-fresh-readings", arm.revision, "measure", **receipt)
    code, body = writer.request("POST", arm.route + "/events", entry)
    assert code == 201, (code, body)
    arm.revision = body["revision"]
    assert writer.request("POST", arm.route + "/events", entry) == (200, {"revision": arm.revision, "replayed": True})
    saved_revision, snapshot = ledger.get(arm.name)
    assert saved_revision == arm.revision and snapshot["measured"]["capacity"] == [item["value"] for item in receipt["readings"]]
    arm.instruments.append("capacity")
    assert arm.plan(writer, "instrument-plan") is None
    probes = arm.refine(writer, "race-fresh")
    return {"provider": arm.name, "raceReads": len(seen), "partialVectorReturned": False,
            "invalidBatchesRejected": 4, "legacyVectorRejected": True, "mixedVectorRejected": True,
            "freshReadingsStored": len(receipt["readings"]), "freshProbes": len(probes), "idempotentReplay": True}


def run(checkpoint, weights, *, enforce):
    with TemporaryDirectory(prefix="rtm-instrument-race-") as folder, openapi(regional=True) as http, mcp(regional=True) as stdio:
        root = Path(folder)
        arms = {name: RegionalArm(name, *tool) for name, tool in (("openapi", http), ("mcp", stdio))}
        config, path = root / "scopes.json", root / "instrument.sqlite3"
        scopes = [{**arm.manifest(), **({"require_versioned_measurements": True} if enforce else {})} for arm in arms.values()]
        config.write_text(json.dumps({"scopes": scopes}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        common = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", config)
        options = (*common, *(part for arm in arms.values() for part in ("--versioned-execution-scope", arm.name)))
        with serve(root, options, path, viewer, executor, startup_timeout=180) as (_, _, writer):
            ledger = Ledger(path)
            results = [(guarded if enforce else baseline)(arm, writer, ledger) for arm in arms.values()]
        if enforce:
            process = subprocess.run((sys.executable, "-m", "rtm_service", "audit-schema", "--db", path, *common),
                                     capture_output=True, text=True, check=True, timeout=180)
            audit = json.loads(process.stdout)
            assert audit == {name: arm.revision for name, arm in arms.items()}
            return {"run": 439, "accepted": True, "results": results, "audit": audit, "approvedCustomerCases": 0}
    return {"run": 438, "baselineGapReproduced": True, "results": results, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--guarded", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, enforce=args.guarded), indent=2))
