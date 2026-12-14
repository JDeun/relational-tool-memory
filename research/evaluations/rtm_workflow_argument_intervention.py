"""Check whether an approved boundary intervention resolves a grounded tool preview."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory

from rtm_policy_bound_learning import Arm
from rtm_schema_optional_arguments import mcp, openapi
from rtm_schema_release import serve
from rtm_service.versioned_execution import execute_versioned


ORIGINAL = {"openapi": 3, "mcp": 8}
UPDATED = {"openapi": 8, "mcp": 3}
BOUNDARY = 7


def read_drafts(path):
    raw = path.read_bytes()
    outcome = json.loads(raw)
    assert outcome["run"] in (424, 426)
    drafts = []
    for row in outcome["cases"]:
        if row.get("inputMatched"):
            response = row["response"]
            drafts.append((row["language"], row["case"], response))
    return drafts, sha256(raw).hexdigest(), outcome["run"], outcome["accepted"]


def verified_expectation(arm, value, capacity):
    return int(value > capacity if arm.name == "openapi" else value >= capacity)


def trained(writer, arm, capacity, label):
    assert arm.tool[3](capacity, False) == {"configured": True}
    version = arm.tool[6]["snapshot"]()["policy_version"]
    arm.activate(writer, version)
    _, probes = arm.learn(writer, label)
    return version, [arm.grid[probe["point"]] for probe in probes]


def checked_outcome(arm, writer, count, label, capacity):
    result = arm.execute(writer, count, label)
    probability = result["forecast"].get("probability")
    expected = verified_expectation(arm, count, capacity)
    assert result["outcome"] == expected
    return {"outcome": expected, "probability": probability,
            "correct": probability is not None and int(probability >= .5) == expected}


def evaluate(writer, arms, drafts):
    rows = []
    for language, index, response in drafts:
        arm = arms[response["scope"]]
        assert response["schema_sha256"] == arm.schema.digest
        count = response["argument"]["value"]
        result = checked_outcome(arm, writer, count, f"workflow/{language}/{index}", ORIGINAL[arm.name])
        rows.append({"scope": arm.name, "language": language, "count": count, **result})
    return rows


def change_policy(arm, writer):
    hooks = arm.tool[6]
    before = hooks["count"]()
    attempt = sha256(f"{arm.name}/workflow-policy-race".encode()).hexdigest()

    def snapshot(_):
        return {**hooks["snapshot"](), "measurements": {}}

    def forecast(envelope):
        status, result = writer.request("POST", arm.route + "/versioned-forecast", envelope)
        assert status == 200 and result["status"] == "predicted"
        assert int(result["probability"] >= .5) == verified_expectation(arm, BOUNDARY, ORIGINAL[arm.name])
        assert arm.tool[3](UPDATED[arm.name], False) == {"configured": True}
        return result

    result = execute_versioned(arm.query(BOUNDARY), attempt, snapshot=snapshot, forecast=forecast,
                               execute=lambda query, version, key: hooks["execute"](query["payload"], version, key))
    assert result["status"] == "policy_changed" and hooks["count"]() == before
    assert hooks["lookup"](attempt) is None
    now = hooks["snapshot"]()["policy_version"]
    status, withheld = writer.request("POST", arm.route + "/versioned-forecast",
                                      {"forecast": arm.query(BOUNDARY), "attempt": "c" * 64, "policy_version": now})
    assert status == 200 and withheld["status"] == "abstained" and "probability" not in withheld
    arm.activate(writer, now)
    _, probes = arm.learn(writer, "after-policy-change")
    refreshed = checked_outcome(arm, writer, BOUNDARY, "workflow-relearned", UPDATED[arm.name])
    return {"scope": arm.name, "staleExecutionBlocked": True, "newVersionAbstained": True,
            "afterProbes": [arm.grid[probe["point"]] for probe in probes], **refreshed}


def trial(checkpoint, weights, drafts, *, augmented):
    with TemporaryDirectory(prefix="rtm-workflow-tool-intervention-") as temp, openapi(True) as http, mcp(True) as parcel:
        root = Path(temp)
        arms = {"openapi": Arm("openapi", http, bound=True), "mcp": Arm("mcp", parcel, bound=True)}
        if augmented:
            for arm in arms.values():
                arm.grid = tuple(sorted({*arm.grid, BOUNDARY}))
        manifest = root / "scopes.json"
        manifest.write_text(json.dumps({"scopes": [arm.manifest() for arm in arms.values()]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        cli = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", manifest,
               *(part for name in arms for part in ("--versioned-execution-scope", name)))
        with serve(root, cli, root / "workflow.sqlite3", viewer, executor, startup_timeout=180) as (_, _, writer):
            interventions = {name: trained(writer, arm, ORIGINAL[name], "initial")[1] for name, arm in arms.items()}
            rows = evaluate(writer, arms, drafts)
            shifts = [change_policy(arm, writer) for arm in arms.values()] if augmented else []
    return {"interventions": interventions, "selectedBoundary": BOUNDARY in interventions["mcp"],
            "correct": sum(row["correct"] for row in rows), "rows": rows, "policyChanges": shifts}


def run(checkpoint, weights, evidence):
    drafts, digest, source_run, qualified = read_drafts(evidence)
    old = trial(checkpoint, weights, drafts, augmented=False)
    new = trial(checkpoint, weights, drafts, augmented=True)
    old_boundary = [row for row in old["rows"] if row["scope"] == "mcp" and row["count"] == BOUNDARY]
    required = 12 if source_run == 424 else 16
    accepted = (qualified and new["correct"] == len(drafts) == required and len(old_boundary) == 4
                and all(row["probability"] is None for row in old_boundary)
                and new["selectedBoundary"] and all(row["correct"] for row in new["policyChanges"]))
    return {"run": 425 if source_run == 424 else 427, "accepted": accepted, "sourceRun": source_run,
            "evidenceSha256": digest, "boundDrafts": len(drafts),
            "sparse": old, "augmented": new, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.evidence), indent=2))
