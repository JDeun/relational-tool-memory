"""Bind an independently reviewed field decision to the exact inputs scored locally."""

import argparse
from base64 import b64encode
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

from rtm_field_cohort import reconcile
from rtm_field_readiness import (CAPTURE_FIELDS, COMPARISONS, PAIRED_UTILITY, SHA1, SHA256, decode, evaluate,
                                 exact, policy_from, require, time_utc)


SCHEMA = "rtm/field-approval/1"
COHORT_SCHEMA = "rtm/field-approval/2"
VERIFIER = Path(__file__).with_name("verify-field-receipts.mjs").resolve()
TRUST_BINDING = ("capture", "release_commit", "reference_sha256", "policy_sha256")


def checked_signatures(capture_id, statement, receipts, trust_keys, version):
    exact(receipts, ("data_owner", "reviewer"))
    query = {"version": version, "capture": capture_id, "data": b64encode(statement).decode("ascii"),
             "ownerKey": trust_keys[0], "reviewerKey": trust_keys[1], "ownerReceipt": receipts["data_owner"],
             "reviewerReceipt": receipts["reviewer"]}
    env = {name: value for name, value in os.environ.items() if name not in ("NODE_OPTIONS", "NODE_PATH")}
    result = subprocess.run(["node", str(VERIFIER)], input=json.dumps(query), text=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, env=env)
    require(result.returncode == 0, "The two independent field receipts did not verify.")


def admit(traces, policy_bytes, capture_bytes, statement, receipts, deployment, trust_keys, instant,
          *, cohort=None, pseudonym_key=None):
    policy = policy_from(decode(policy_bytes))
    capture = decode(capture_bytes)
    comparison = ("comparison",) if isinstance(capture, dict) and "comparison" in capture else ()
    exact(capture, (*CAPTURE_FIELDS, *comparison))
    require(not comparison or capture["comparison"] in COMPARISONS, "Unknown capture comparison.")
    require(isinstance(capture["release_commit"], str) and SHA1.fullmatch(capture["release_commit"]),
            "Expected a full registered release commit.")
    for key in ("capture", "reference_sha256", "tracesSha256"):
        require(isinstance(capture[key], str) and SHA256.fullmatch(capture[key]), "Invalid capture metadata digest.")
    require(type(capture["cases"]) is int and type(capture["labeled"]) is int
            and 0 <= capture["labeled"] <= capture["cases"], "Invalid captured result counts.")
    binding = (*TRUST_BINDING, *comparison)
    exact(deployment, binding)
    approved = decode(statement)
    schema = approved.get("schema") if isinstance(approved, dict) else None
    require(schema in (SCHEMA, COHORT_SCHEMA), "Unexpected field approval format.")
    with_cohort = schema == COHORT_SCHEMA
    require(not comparison or with_cohort, "A paired comparison requires a signed upstream register.")
    require(PAIRED_UTILITY not in policy or with_cohort, "A paired utility gate requires a signed upstream register.")
    require((cohort is not None, pseudonym_key is not None) == (with_cohort, with_cohort),
            "Cohort approval requires exactly the upstream register and its pseudonym key.")
    fields = ("schema", "capture_sha256", "policy_sha256", "approved_at", "expires_at")
    exact(approved, (*fields, "cohort_sha256") if with_cohort else fields)
    policy_hash = sha256(policy_bytes).hexdigest()
    require(all(capture[field] == deployment[field] for field in binding if field != "policy_sha256")
            and deployment["policy_sha256"] == policy_hash, "Capture and policy must match the trusted deployment.")
    require(approved["capture_sha256"] == sha256(capture_bytes).hexdigest() and approved["policy_sha256"] == policy_hash,
            "Approval does not bind these capture and policy bytes.")
    approved_at, expires_at = time_utc(approved["approved_at"]), time_utc(approved["expires_at"])
    require(approved_at <= instant < expires_at, "Field approval is expired or not yet valid.")
    version = 2 if with_cohort else 1
    checked_signatures(capture["capture"], statement, receipts, trust_keys, version)
    coverage = {}
    if with_cohort:
        matched = reconcile(cohort, traces, capture_bytes, pseudonym_key)
        require(matched["cohortSha256"] == approved["cohort_sha256"], "Approval does not bind the upstream register bytes.")
        require(matched["complete"], "The signed upstream register and capture do not reconcile.")
        coverage = {"cohortSha256": matched["cohortSha256"], "cohortVerified": True, "enrolled": matched["enrolled"]}
        traces.seek(0)
    report = evaluate(traces, policy)
    require((report["sourceKind"], report["releaseCommit"], report["tracesSha256"], report["cases"], report["labeled"])
            == (capture["source_kind"], capture["release_commit"], capture["tracesSha256"], capture["cases"], capture["labeled"]),
            "The verified capture does not match the scored observations.")
    require(report.get("comparison") == capture.get("comparison"), "The verified trace uses a different comparison.")
    if comparison:
        coverage["comparison"] = capture["comparison"]
    if PAIRED_UTILITY in policy:
        coverage["pairedUtility"] = report["pairedUtility"]
    return {"schema": f"rtm/field-admission-result/{version}", "releaseCommit": report["releaseCommit"],
            "sourceKind": report["sourceKind"], "cases": report["cases"], "tracesSha256": report["tracesSha256"],
            "policySha256": policy_hash, "approvalSha256": sha256(statement).hexdigest(), "signedReviewVerified": True,
            "passedMetricGates": report["passedMetricGates"],
            "passedAttestedFieldGate": report["eligiblePendingSourceVerification"], **coverage}


def main():
    parser = argparse.ArgumentParser()
    for name in ("traces", "policy", "capture", "approval", "receipts", "trust"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--pseudonym-key", type=Path)
    args = parser.parse_args()
    if bool(args.cohort) != bool(args.pseudonym_key):
        parser.error("--cohort and --pseudonym-key must be supplied together")
    try:
        trust = decode(args.trust.read_bytes())
        exact(trust, ("deployment", "data_owner_key", "reviewer_key"))
        root = args.trust.resolve().parent
        keys = tuple((root / trust[field]).read_text() for field in ("data_owner_key", "reviewer_key"))
        parameters = (args.policy.read_bytes(), args.capture.read_bytes(), args.approval.read_bytes(),
                      decode(args.receipts.read_bytes()), trust["deployment"], keys, datetime.now(timezone.utc))
        with args.traces.open("rb") as traces:
            if args.cohort is None:
                outcome = admit(traces, *parameters)
            else:
                with args.cohort.open("rb") as cohort, args.pseudonym_key.open("rb") as key:
                    outcome = admit(traces, *parameters, cohort=cohort, pseudonym_key=key.read(33))
    except (OSError, ValueError, TypeError, RecursionError, subprocess.TimeoutExpired):
        raise SystemExit("Could not verify the signed field evidence against the trusted deployment and policy.") from None
    print(json.dumps(outcome, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
