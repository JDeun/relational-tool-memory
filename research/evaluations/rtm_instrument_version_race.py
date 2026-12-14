"""Check the evidence journal when a provider changes policy within an instrument plan."""

import argparse
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory

from rtm_schema_release import event, serve
from rtm_service.ledger import Ledger
from rtm_workflow_payload_transports import mcp, openapi
from rtm_workflow_regional_policy import RegionalArm, SITES


def open_plan(arm, writer, label):
    arm.record(writer, "policy_epoch", f"{label}-policy")
    affected = "amber" if arm.name == "openapi" else "slate"
    for site in SITES:
        arm.collect(writer, arm.points.index((site, affected, 5)), "observe", f"{label}-{site}")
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


def run(checkpoint, weights):
    with TemporaryDirectory(prefix="rtm-instrument-race-") as folder, openapi(regional=True) as http, mcp(regional=True) as stdio:
        root = Path(folder)
        arms = {name: RegionalArm(name, *tool) for name, tool in (("openapi", http), ("mcp", stdio))}
        config, path = root / "scopes.json", root / "instrument.sqlite3"
        config.write_text(json.dumps({"scopes": [arm.manifest() for arm in arms.values()]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        options = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", config,
                   *(part for arm in arms.values() for part in ("--versioned-execution-scope", arm.name)))
        with serve(root, options, path, viewer, executor, startup_timeout=180) as (_, _, writer):
            ledger = Ledger(path)
            results = [baseline(arm, writer, ledger) for arm in arms.values()]
    return {"run": 438, "baselineGapReproduced": True, "results": results, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights), indent=2))
