"""Exercise signed field review without claiming any customer evidence."""

from base64 import b64encode
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess

from rtm_field_attestation import SCHEMA, admit
from rtm_field_readiness import STAMP
from rtm_field_readiness_fixture import POLICY, fixture


SIGN = """
import {readFileSync} from "node:fs";
import {generateKeyPairSync} from "node:crypto";
import {issueScopeReceipt} from "./research/autoresearch/scope-receipt.mjs";
const input = JSON.parse(readFileSync(0, "utf8"));
const owner = generateKeyPairSync("ed25519");
const reviewer = generateKeyPairSync("ed25519");
const key = pair => pair.publicKey.export({type:"spki",format:"pem"});
const seal = (pair, role, data) => issueScopeReceipt({id:input.capture,
  contract:"rtm/field-approval/"+role+"/1",bytes:Buffer.from(data,"base64")},true,pair.privateKey);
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
    signed = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", SIGN],
                        input=json.dumps({"capture": capture["capture"], "statements": {
                            label: b64encode(dump(value)).decode() for label, value in statements.items()}}),
                        text=True, cwd=Path(__file__).resolve().parents[2], timeout=10))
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
                      "signed_bad_metrics_rejected": not poor["passedAttestedFieldGate"], "rejected_cases": list(failures)},
                     indent=2))


if __name__ == "__main__":
    main()
