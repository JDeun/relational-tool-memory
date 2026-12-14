"""Rehearse the full authorized field workflow on real Qwen and noncustomer tools."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from rtm_field_attestation import SCHEMA as APPROVAL, TRUST_BINDING
from rtm_field_cohort import BINDING, SCHEMA as COHORT
from rtm_field_readiness_fixture import POLICY
from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import API, serve
from rtm_service.shadow import now_utc, stamp
from rtm_shadow_capture import MARKER, MODEL_LIMIT, OUTSIDE, REFERENCE, SCHEMA, SCOPES, initialize, put_label, request
from test_rtm_service import Client


EVALUATIONS = Path(__file__).resolve().parent
KEYGEN = """
import {generateKeyPairSync} from 'node:crypto';
import {writeFileSync} from 'node:fs';
const [privatePath, publicPath] = process.argv.slice(1);
const keys = generateKeyPairSync('ed25519');
writeFileSync(privatePath, keys.privateKey.export({type: 'pkcs8', format: 'pem'}), {mode: 0o600});
writeFileSync(publicPath, keys.publicKey.export({type: 'spki', format: 'pem'}));
"""


def write_json(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    return path


def run(*command, expected=0):
    result = subprocess.run(command, capture_output=True, check=False, timeout=30)
    assert result.returncode == expected, (command[0], result.returncode, result.stderr.decode()[-1000:])
    return result.stdout


def register(handle, scope, attempt):
    record = {"scope": scope, "event": attempt["event"], "eligible_at": stamp(now_utc())}
    handle.write(json.dumps(record) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def collect(directory, checkpoint, weights, release):
    schema = ToolSchema(SCHEMA)
    database = directory / "memory.sqlite3"
    trace = directory / "trace.jsonl"
    key_path = directory / "pseudonym-key"
    key_path.write_bytes(secrets.token_bytes(32))
    tokens = {role: secrets.token_hex(24) for role in ("viewer", "executor", "predictor", "observer")}
    for role, token in tokens.items():
        (directory / role).write_text(token)
    points = [{"payload": {"units": index, "annotation": "a" * len(MARKER)}, "context": {}}
              for index in range(MODEL_LIMIT + 1)]
    manifest = write_json(directory / "manifest.json", {"scopes": [
        {"name": scope, "schema": schema.document, "compound": False, "points": points}
        for scope in (*SCOPES, OUTSIDE)]})
    binding = {"capture": secrets.token_hex(32), "release_commit": release, "source_kind": "fixture",
               "reference_sha256": REFERENCE}
    options = write_json(directory / "shadow.json", {"capture": {**binding, "scopes": list(SCOPES), "timeout_ms": 3000},
                         "database": "shadow.sqlite3", "key_file": key_path.name,
                         "prediction_token_file": "predictor", "outcome_token_file": "observer"})
    roster = write_json(directory / "upstream.jsonl", {"schema": COHORT, **binding})
    complete = directory / "upstream-complete.jsonl"
    common = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", manifest,
              "--shadow-config", options)
    with (serve(directory, common, database, tokens["viewer"], tokens["executor"]) as (_, read, write),
          roster.open("a") as enrolled):
        reference, _ = initialize(schema, write, directory)
        predictor, observer = (Client(read.port, tokens[role]) for role in ("predictor", "observer"))
        for index, (scope, cap) in enumerate(SCOPES.items()):
            seeds = {0, cap, cap + 1, MODEL_LIMIT}
            held = [point for point in range(1, MODEL_LIMIT) if point not in seeds and point % 3 == index][:12]
            assert len(held) == 12
            for sequence, point in enumerate(held):
                attempt = request(schema, sequence, point, reference[scope])
                register(enrolled, scope, attempt)
                status, response = predictor.request("POST", f"{API}/{scope}/shadow-forecast", attempt)
                assert status == 200 and response["status"] == "predicted" and not response["replayed"]
                put_label(observer, scope, attempt, cap)
            if index == 0:
                sleep(1.1)
        complete.write_bytes(roster.read_bytes())
        register(enrolled, scope, request(schema, "not-dispatched", 17, reference[scope]))

    capture = directory / "capture.json"
    capture.write_bytes(run(sys.executable, "-m", "rtm_service", "export-shadow", "--db", directory / "shadow.sqlite3",
                            "--output", trace))
    reconcile = (sys.executable, EVALUATIONS / "rtm_field_cohort.py", "--traces", trace, "--capture", capture,
                 "--pseudonym-key", key_path)
    full = json.loads(run(*reconcile, "--cohort", complete))
    incomplete = json.loads(run(*reconcile, "--cohort", roster, expected=2))
    assert full["complete"] and full["matched"] == full["captured"] == 36
    assert incomplete["missing"] == 1 and incomplete["unregistered"] == 0 and not incomplete["complete"]
    assert all(json.loads(capture.read_bytes())[field] == binding[field] for field in BINDING)
    return trace, capture, full


def signed_review(directory, trace, capture):
    policy = write_json(directory / "policy.json", {**POLICY, "minimum_cases": 36, "minimum_scopes": 3,
                        "minimum_labels_per_scope": 12, "minimum_label_rate": 1, "minimum_window_seconds": 1})
    metadata = json.loads(capture.read_bytes())
    policy_hash = sha256(policy.read_bytes()).hexdigest()
    now = now_utc()
    approval = write_json(directory / "approval.json", {"schema": APPROVAL, "policy_sha256": policy_hash,
                          "capture_sha256": sha256(capture.read_bytes()).hexdigest(), "approved_at": stamp(now),
                          "expires_at": stamp(now + timedelta(minutes=5))})
    approved_deployment = {**metadata, "policy_sha256": policy_hash}
    trust = {"deployment": {key: approved_deployment[key] for key in TRUST_BINDING}}
    receipts = {}
    for role in ("data-owner", "reviewer"):
        private, public = (directory / f"{role}-{name}.pem" for name in ("private", "public"))
        run("node", "--input-type=module", "-e", KEYGEN, private, public)
        receipts[role.replace("-", "_")] = json.loads(run("node", EVALUATIONS / "issue-field-receipt.mjs",
                                                        role, capture, policy, approval, private))
        trust[f"{role.replace('-', '_')}_key"] = public.name
    receipts_path = write_json(directory / "receipts.json", receipts)
    trust_path = write_json(directory / "trust.json", trust)
    command = (sys.executable, EVALUATIONS / "rtm_field_attestation.py", "--traces", trace, "--capture", capture,
               "--approval", approval, "--receipts", receipts_path, "--trust", trust_path, "--policy")
    report = json.loads(run(*command, policy))
    assert report["signedReviewVerified"] and report["passedMetricGates"] and not report["passedAttestedFieldGate"]
    modified = directory / "modified-policy.json"
    modified.write_bytes(policy.read_bytes() + b" ")
    assert run(*command, modified, expected=1) == b""
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release", required=True)
    args = parser.parse_args()
    signal.alarm(180)
    started = monotonic()
    os.umask(0o077)
    with TemporaryDirectory(prefix="rtm-field-workflow-") as temp:
        directory = Path(temp)
        trace, capture, complete = collect(directory, args.checkpoint, args.weights, args.release)
        report = signed_review(directory, trace, capture)
        assert complete["tracesSha256"] == report["tracesSha256"] and complete["matched"] == report["cases"] == 36
    print(json.dumps({"run": 280, "decision": "keep", "seconds": monotonic() - started,
                      "cohort": complete, "review": report, "omittedDispatchDetected": True,
                      "modifiedPolicyRejected": True, "approvedCustomerCases": 0}, indent=2))


if __name__ == "__main__":
    main()
