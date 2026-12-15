"""Exercise signed field review without claiming any customer evidence."""

from base64 import b64encode
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess

from rtm_field_attestation import COHORT_SCHEMA, SCHEMA, admit
from rtm_field_cohort import SCHEMA as REGISTER_SCHEMA
from rtm_field_readiness import (COMPARISON, DISPATCH_COMPARISON, DISPATCH_COMPARISONS, EXTERNAL_COMPARISONS,
                                 EXTERNAL_DISPATCH_COMPARISON, PAIRED_UTILITY, RECEIPT_DISPATCH_COMPARISON,
                                 FALLBACK_COMPARISON, PAIRED_STAMP, STAMP, VERSIONED_COMPARISON,
                                 VERSIONED_COMPARISONS, evaluate, sample_from)
from rtm_field_readiness_fixture import POLICY, fixture
from rtm_field_trace_join import pseudonym


SIGN = """
import {readFileSync} from "node:fs";
import {generateKeyPairSync} from "node:crypto";
import {issueScopeReceipt} from "./research/autoresearch/scope-receipt.mjs";
const input = JSON.parse(readFileSync(0, "utf8"));
const owner = generateKeyPairSync("ed25519");
const reviewer = generateKeyPairSync("ed25519");
const key = pair => pair.publicKey.export({type:"spki",format:"pem"});
const seal = (pair, role, data) => {
  const bytes = Buffer.from(data,"base64");
  const version = JSON.parse(bytes).schema.split("/").at(-1);
  return issueScopeReceipt({id:input.capture,contract:"rtm/field-approval/"+role+"/"+version,bytes},true,pair.privateKey);
};
const envelopes = Object.fromEntries(Object.entries(input.statements).map(([label, data]) => [label,
  {data_owner:seal(owner,"data-owner",data),reviewer:seal(reviewer,"reviewer",data)}]));
const sameKey = {data_owner:envelopes.main.data_owner,reviewer:seal(owner,"reviewer",input.statements.main)};
console.log(JSON.stringify({owner:key(owner),reviewer:key(reviewer),sameKey,envelopes,untrusted:key(generateKeyPairSync("ed25519"))}));
"""


def dump(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return sha256(value).hexdigest()


def encoding(rows):
    return b"\n".join(map(dump, rows)) + b"\n"


def signatures_for(capture, statements):
    return json.loads(subprocess.check_output(["node", "--input-type=module", "-e", SIGN],
                      input=json.dumps({"capture": capture, "statements": {
                          label: b64encode(dump(value)).decode() for label, value in statements.items()}}),
                      text=True, cwd=Path(__file__).resolve().parents[2], timeout=10))


def paired_review(now, comparison=COMPARISON):
    key = b"t" * 32
    binding = {"capture": "e"*64, "release_commit": "a"*40, "source_kind": "fixture",
               "reference_sha256": "c"*64, "comparison": comparison}
    registered, pairs = [], []
    cases = fixture()
    if comparison in VERSIONED_COMPARISONS:
        cases += cases[:2]
    for index, sample in enumerate(cases):
        scope, event = f"scope-{index % 2}", digest(f"pair-{index}".encode())
        registered.append({"scope": scope, "event": event, "eligible_at": sample["prediction_at"]})
        pairs.append({**sample, "event": pseudonym(key, binding["capture"], "event", scope, event),
                      "scope": pseudonym(key, binding["capture"], "scope", scope), "reference_probability": None,
                      "pair": {"candidate_status": "tentative", "reference_status": "abstained", "revision": 7}})
        if comparison in EXTERNAL_COMPARISONS:
            pairs[-1].update(reference_probability=sample["reference_probability"],
                             pair={"candidate_status": "structural", "reference_status": "predicted", "revision": 7})
        if comparison in VERSIONED_COMPARISONS:
            version = digest(f"version-{index}".encode())
            execution = {"status": "completed", "policy_version": version, "reported_version": version,
                         "reported_at": sample["outcome_at"]}
            if comparison in DISPATCH_COMPARISONS:
                execution["dispatch_at"] = sample["prediction_at"]
            if index >= 24:
                execution["status"] = "policy_changed" if index == 24 else "unverified"
                execution["reported_version"] = ("a" * 64) if index == 24 else None
                pairs[-1].update(outcome=None, outcome_at=None)
                if comparison in EXTERNAL_COMPARISONS and execution["status"] == "unverified":
                    execution["dispatch_at"] = None
                    pairs[-1].update(status="error", rtm_probability=None,
                                     pair={"candidate_status": "error", "reference_status": "predicted", "revision": None})
            if comparison == RECEIPT_DISPATCH_COMPARISON:
                execution["receipt_verified"] = execution["status"] == "completed"
            pairs[-1]["execution"] = execution
    header = {"schema": PAIRED_STAMP, "source_kind": binding["source_kind"], "release_commit": binding["release_commit"],
              "comparison": comparison}
    traces = encoding((header, *pairs))
    register_header = {"schema": REGISTER_SCHEMA, **binding}
    roster = encoding((register_header, *registered))
    altered = encoding(({field: value for field, value in register_header.items() if field != "comparison"}, *registered))
    capture = {**binding, "tracesSha256": digest(traces), "cases": len(pairs), "labeled": 24}
    gate = {PAIRED_UTILITY: {"minimum_paired_label_rate": .9, "minimum_paired_labels_per_scope": 12}}
    scoring = {**POLICY, **gate} if comparison == RECEIPT_DISPATCH_COMPARISON else POLICY
    policy = dump(scoring)
    trust = {field: value for field, value in binding.items() if field != "source_kind"}
    trust["policy_sha256"] = digest(policy)
    statement = {"schema": COHORT_SCHEMA, "capture_sha256": digest(dump(capture)), "policy_sha256": digest(policy),
                 "cohort_sha256": digest(roster), "approved_at": "2026-01-29T00:00:00Z", "expires_at": "2026-02-02T00:00:00Z"}
    wrong_register = {**statement, "cohort_sha256": digest(altered)}
    unsigned_cohort = {field: value for field, value in statement.items() if field != "cohort_sha256"}
    unsigned_cohort["schema"] = SCHEMA
    signed = signatures_for(capture["capture"], {"main": statement, "changed": wrong_register, "no_cohort": unsigned_cohort})
    keys = signed["owner"], signed["reviewer"]

    def attempt(approval, signatures, deployment, register):
        return admit(BytesIO(traces), policy, dump(capture), dump(approval), signed["envelopes"][signatures],
                     deployment, keys, now, cohort=BytesIO(register) if register is not None else None,
                     pseudonym_key=key if register is not None else None)

    valid = attempt(statement, "main", trust, roster)
    assert valid["comparison"] == comparison and valid["enrolled"] == len(pairs)
    assert valid["cohortVerified"] and valid["passedMetricGates"] and not valid["passedAttestedFieldGate"]
    negative = {"unsigned_register": (unsigned_cohort, "no_cohort", trust, None),
                "missing_comparison_in_register": (wrong_register, "changed", trust, altered),
                "wrong_trusted_comparison": (statement, "main", {**trust, "comparison": "changed"}, roster)}
    for name, arguments in negative.items():
        try:
            attempt(*arguments)
        except ValueError:
            continue
        raise AssertionError(f"Unexpectedly accepted {name}.")
    sample = {field: value for field, value in pairs[0].items() if field != "execution"}
    reference = {**sample, "reference_probability": sample["rtm_probability"],
                 "pair": {**sample["pair"], "candidate_status": "structural", "reference_status": "predicted"}}
    sample_from(reference, comparison=FALLBACK_COMPARISON)
    try:
        sample_from({**reference, "rtm_probability": 0.5}, comparison=FALLBACK_COMPARISON)
    except ValueError:
        pass
    else:
        raise AssertionError("Fallback accepted an overwritten structural forecast.")
    report = {"labeled": capture["labeled"], "signedCohortVerified": valid["cohortVerified"], "rejected": list(negative)}
    if comparison in VERSIONED_COMPARISONS:
        evidence = evaluate(BytesIO(traces), scoring)
        assert evidence["executionResponses"] == {"completed": 24, "policy_changed": 1, "unverified": 1}
        assert evidence["rates"]["errors"] == 1 / 26
        altered = {**pairs[0], "execution": {**pairs[0]["execution"], "reported_version": "a"*64}}
        try:
            sample_from(altered, comparison=comparison)
        except ValueError:
            report["wrongExecutedVersionRejected"] = True
        else:
            raise AssertionError("A labeled policy-version mismatch was accepted.")
        report["executions"] = evidence["executionResponses"]
    if comparison in DISPATCH_COMPARISONS:
        altered = {**pairs[0], "execution": {**pairs[0]["execution"], "dispatch_at": None}}
        try:
            sample_from(altered, comparison=comparison)
        except ValueError:
            report["missingDispatchRejected"] = True
        else:
            raise AssertionError("An outcome without a dispatch grant was accepted.")
    if comparison == RECEIPT_DISPATCH_COMPARISON:
        assert valid["pairedUtility"] == evidence["pairedUtility"]
        for value in (False, 1, None):
            altered = {**pairs[0], "execution": {**pairs[0]["execution"], "receipt_verified": value}}
            try:
                sample_from(altered, comparison=comparison)
            except ValueError:
                continue
            raise AssertionError("A completed outcome lacked an affirmative receipt verification.")
        report["invalidReceiptVerificationRejected"] = True
    if comparison in EXTERNAL_COMPARISONS:
        assert evidence["referenceResponses"] == {"predicted": 26}
        assert evidence["pooledBrier"]["rtm"] < evidence["pooledBrier"]["reference"]
        report["failedCandidatePreservedReference"] = True
    return report


def main():
    cases = fixture()
    metadata = {"schema": STAMP, "source_kind": "fixture", "release_commit": "a" * 40}
    trace = encoding((metadata, *cases))
    capture = {"capture": "b"*64, "release_commit": "a"*40, "source_kind": "fixture",
               "reference_sha256": "c"*64, "tracesSha256": digest(trace), "cases": 24, "labeled": 24}
    policy = dump(POLICY)
    binding = {key: capture[key] for key in ("capture", "release_commit", "reference_sha256")}
    binding["policy_sha256"] = digest(policy)
    now = datetime(2026, 2, 1, tzinfo=timezone.utc)
    statement = {"schema": SCHEMA, "capture_sha256": digest(dump(capture)), "policy_sha256": digest(policy),
                 "approved_at": "2026-01-29T00:00:00Z", "expires_at": "2026-02-02T00:00:00Z"}
    relabeled = {**capture, "source_kind": "customer-shadow"}
    traces_failed = encoding((metadata, *({**item, "elapsed_ms": 500} for item in cases)))
    failed_capture = {**capture, "tracesSha256": digest(traces_failed)}
    statements = {"main": statement, "relabel": {**statement, "capture_sha256": digest(dump(relabeled))},
                  "poor": {**statement, "capture_sha256": digest(dump(failed_capture))}}
    signed = signatures_for(capture["capture"], statements)
    receipts = signed["envelopes"]["main"]
    keys = signed["owner"], signed["reviewer"]

    def score(*, trace_bytes=trace, captured=capture, approval=statement, policy_bytes=policy,
              signatures=receipts, trusted=binding, public=keys, instant=now):
        return admit(BytesIO(trace_bytes), policy_bytes, dump(captured), dump(approval), signatures, trusted, public, instant)

    valid = score()
    assert valid["signedReviewVerified"] and valid["passedMetricGates"] and not valid["passedAttestedFieldGate"]
    poor = score(trace_bytes=traces_failed, captured=failed_capture, approval=statements["poor"],
                 signatures=signed["envelopes"]["poor"])
    assert poor["signedReviewVerified"] and not poor["passedMetricGates"] and not poor["passedAttestedFieldGate"]
    failures = {
        "one_signature": {"signatures": {"data_owner": receipts["data_owner"]}},
        "swapped_roles": {"signatures": {"data_owner": receipts["reviewer"], "reviewer": receipts["data_owner"]}},
        "one_key": {"signatures": signed["sameKey"], "public": (signed["owner"], signed["owner"])},
        "untrusted_key": {"public": (signed["untrusted"], signed["reviewer"])},
        "expired": {"instant": datetime(2026, 2, 2, tzinfo=timezone.utc)},
        "different_trace": {"trace_bytes": traces_failed},
        "different_policy": {"policy_bytes": policy + b" "},
        "different_reference": {"captured": {**capture, "reference_sha256": "d"*64},
                                "trusted": {**binding, "reference_sha256": "d"*64}},
        "different_release": {"trusted": {**binding, "release_commit": "d"*40}},
        "relabel_source": {"captured": relabeled, "approval": statements["relabel"],
                           "signatures": signed["envelopes"]["relabel"]},
    }
    for name, arguments in failures.items():
        try:
            score(**arguments)
        except ValueError:
            continue
        raise AssertionError(f"Unexpectedly accepted {name}.")
    print(json.dumps({"run": 275, "decision": "keep", "verified_independent_receipts": valid["signedReviewVerified"],
                      "healthy_fixture_passed_metrics": valid["passedMetricGates"], "approved_customer_cases": 0,
                      "signed_bad_metrics_rejected": not poor["passedAttestedFieldGate"], "rejected_cases": list(failures),
                      "pairedComparison": paired_review(now), "versionedComparison": paired_review(now, VERSIONED_COMPARISON),
                      "dispatchComparison": paired_review(now, DISPATCH_COMPARISON),
                      "externalDispatchComparison": paired_review(now, EXTERNAL_DISPATCH_COMPARISON),
                      "receiptDispatchComparison": paired_review(now, RECEIPT_DISPATCH_COMPARISON)},
                     indent=2))


if __name__ == "__main__":
    main()
