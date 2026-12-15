"""Run the regional learning, correction, and receipt-bound evaluation in one service."""

import argparse
from contextlib import ExitStack
from datetime import timedelta
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import secrets
from statistics import mean
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from rtm_service.shadow import RECEIPT_DISPATCH_COMPARISON, export, now_utc, stamp
from rtm_service.versioned_execution import execute_versioned
from rtm_field_attestation import COHORT_SCHEMA, admit
from rtm_field_attestation_fixture import digest, dump, signatures_for
from rtm_field_readiness import PAIRED_UTILITY, evaluate
from rtm_field_readiness_fixture import POLICY
from rtm_schema_release import serve
from rtm_schema_versioned_execution import VersionedCaptureTrial
from rtm_workflow_regional_policy import HELD, SITES, RegionalArm, attempt, quota_comparisons
from rtm_workflow_payload_transports import TOKENS, mcp, openapi, request_payload


REFERENCE = digest(b"rtm/receipt-bound-regional-same-evidence-thresholds/1")
SCORING = {**POLICY, PAIRED_UTILITY: {"minimum_paired_label_rate": 1, "minimum_paired_labels_per_scope": 12}}


def checked_utility(capture, path):
    metadata = dump(export(path, capture.root / "traces.jsonl"))
    traces = (capture.root / "traces.jsonl").read_bytes()
    roster, policy = capture.register.read_bytes(), dump(SCORING)
    instant = now_utc()
    approval = {"schema": COHORT_SCHEMA, "capture_sha256": digest(metadata), "cohort_sha256": digest(roster),
                "policy_sha256": digest(policy), "approved_at": stamp(instant - timedelta(seconds=1)),
                "expires_at": stamp(instant + timedelta(minutes=1))}
    deployment = {field: capture.metadata[field] for field in ("capture", "comparison", "release_commit", "reference_sha256")}
    deployment["policy_sha256"] = digest(policy)
    signed = signatures_for(capture.metadata["capture"], {"main": approval})
    verified = admit(BytesIO(traces), policy, metadata, dump(approval), signed["envelopes"]["main"], deployment,
                     (signed["owner"], signed["reviewer"]), instant, cohort=BytesIO(roster), pseudonym_key=capture.key)
    metrics = evaluate(BytesIO(traces), SCORING)
    assert verified["cohortVerified"] and verified["signedReviewVerified"] and verified["enrolled"] == metrics["labeled"] == 24
    assert metrics["pairedUtility"] == verified["pairedUtility"] and not verified["passedAttestedFieldGate"]
    return {"labeled": metrics["labeled"], "pooledBrier": metrics["pooledBrier"], "gates": metrics["gates"],
            "pairedUtility": metrics["pairedUtility"], "fieldEligible": False, "signedCohortVerified": True}


def assess(arm, reads, writes, capture):
    probes = arm.learn(writes)
    tuples = list(product(SITES, TOKENS, HELD))
    queries = [arm.query(request_payload(arm.name, amount, lane, site=site)) for site, lane, amount in tuples]
    baseline = [arm.forecast_only(writes, query, f"before-correction-{i}")["probability"] for i, query in enumerate(queries)]
    restore = arm.correct(writes, probes)
    assert restore["probabilitiesRestored"] == len(queries)
    comparator = quota_comparisons(arm)
    captured = SimpleNamespace(name=arm.name, reads=reads, writes=writes)
    actuals = []
    for i, (query, (_, lane, amount), original) in enumerate(zip(queries, tuples, baseline, strict=True)):
        capacity = arm.snapshot(query)["measurements"]["capacity"]
        reference = mean(int((candidate is None or candidate == lane) and compare(amount, capacity))
                         for candidate, compare in comparator)

        def dispatch(body, version, key):
            capture.dispatch(captured, version, key)
            return arm.hooks["execute"](body["payload"], version, key)

        result = execute_versioned(query, attempt(arm.name, f"held-receipt-{i}"), snapshot=arm.snapshot,
            forecast=lambda body: capture.forecast(captured, body, reference_ppm=round(reference * 1_000_000)),
            execute=dispatch, evidence_scope=arm.name)
        assert result["status"] == "completed" and result["forecast"]["probability"] == original
        assert int(original >= .5) == result["outcome"], result
        capture.outcome(captured, result)
        actuals.append(result["outcome"])
    return {"heldForecastsRestoredAndCorrect": len(actuals), "rejections": sum(actuals), "realInterventions": len(probes),
            "discoveredInstruments": arm.instruments, "supportedComparatorRules": len(comparator)}


def run(checkpoint, weights, commit):
    with TemporaryDirectory(prefix="rtm-regional-receipt-utility-") as folder, ExitStack() as stack:
        root = Path(folder)
        arms = {name: RegionalArm(name, *stack.enter_context(provider(regional=True, execution_receipts=True)), guarded=True)
                for name, provider in (("openapi", openapi), ("mcp", mcp))}
        manifest = root / "scopes.json"
        manifest.write_bytes(dump({"scopes": [arm.manifest() for arm in arms.values()]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        capture = VersionedCaptureTrial(root, commit, arms, external_reference=REFERENCE, comparison=RECEIPT_DISPATCH_COMPARISON)
        common = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", manifest,
                  "--shadow-config", capture.config, *(arg for name in arms for arg in ("--versioned-execution-scope", name)))
        with serve(root, common, root / "ledger.sqlite3", viewer, executor, startup_timeout=180) as (_, reads, writes):
            scopes = {name: assess(arm, reads, writes, capture) for name, arm in arms.items()}
        return {"run": 448, "releaseCommit": commit, "providers": scopes,
                "fieldScores": checked_utility(capture, root / "shadow.sqlite3"), "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.release_commit), indent=2, sort_keys=True))
