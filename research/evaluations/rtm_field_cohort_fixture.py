"""Exercise the denominator audit against actual shadow-export bytes and SQLite labels."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rtm_field_cohort import SCHEMA, reconcile
from rtm_field_readiness import evaluate, policy_from
from rtm_field_readiness_fixture import POLICY, digest
from rtm_service.shadow import ShadowCapture, export, stamp


KEY = b"v" * 32
BINDING = {"capture": "7" * 64, "source_kind": "fixture", "release_commit": "a" * 40,
           "reference_sha256": digest("incumbent half")}
START = datetime(2026, 1, 1, tzinfo=timezone.utc)
SCOPES = ("parcel-left", "parcel-right")


def document(value):
    return json.dumps(value, separators=(",", ":")).encode("ascii")


def roster(cases):
    return BytesIO(b"".join(document(item) + b"\n" for item in ({"schema": SCHEMA, **BINDING}, *cases)))


def registration(index):
    return {"scope": SCOPES[index // 16], "event": digest(f"attempt-{index % 16}"),
            "eligible_at": stamp(START + timedelta(seconds=index))}


def capture(directory, name, active):
    ledger = ShadowCapture(directory / f"{name}.db", {**BINDING, "scopes": list(SCOPES), "timeout_ms": 3000}, KEY)
    with closing(sqlite3.connect(":memory:")) as tool:
        tool.execute("CREATE TABLE attempts(body BLOB CHECK(length(body) <= 12))")
        for index in active:
            scope, event = (registration(index)[field] for field in ("scope", "event"))
            length = 8 if index % 2 == 0 else 16
            forecast_at = START + timedelta(seconds=index, milliseconds=20)
            attempt = {"event": event, "reference_sha256": BINDING["reference_sha256"], "reference_ppm": 500_000,
                       "forecast": {"length": length}}
            with patch("rtm_service.shadow.now_utc", return_value=forecast_at):
                identifier, replay = ledger.reserve(scope, attempt)
                assert replay is None
                value = None if index == 3 else {"status": "predicted", "probability": (.1 if length <= 12 else .9),
                                                "revision": 3}
                ledger.finish(identifier, value)
            try:
                tool.execute("INSERT INTO attempts VALUES (?)", (bytes(length),))
            except sqlite3.IntegrityError:
                result = 1
            else:
                result = 0
            measured = forecast_at + timedelta(milliseconds=100)
            with patch("rtm_service.shadow.now_utc", return_value=measured):
                assert ledger.outcome(scope, {"event": event, "outcome_at": stamp(measured), "outcome": result})
    path = directory / f"{name}.jsonl"
    manifest = export(ledger.path, path)
    return path.read_bytes(), document(manifest)


def audited(cases, trace, manifest):
    return reconcile(roster(cases), BytesIO(trace), manifest, KEY)


def rejected(cases, trace, manifest, fragment):
    try:
        audited(cases, trace, manifest)
    except ValueError as error:
        assert fragment in str(error)
        return True
    raise AssertionError("An invalid capture was accepted.")


def main():
    enrolled = list(range(30))
    cases = [registration(index) for index in enrolled]
    with TemporaryDirectory(prefix="rtm-field-cohort-") as temp:
        directory = Path(temp)
        trace, manifest = capture(directory, "full", enrolled)
        missing_trace, missing_manifest = capture(directory, "missing", enrolled[1:])
        swapped_trace, swapped_manifest = capture(directory, "swapped", [*enrolled[1:], 31])
    full = audited(cases, trace, manifest)
    assert full["complete"] and full["matched"] == len(enrolled)
    assert full["cohortSha256"] == sha256(roster(cases).read()).hexdigest()
    omission = audited(cases, missing_trace, missing_manifest)
    assert not omission["complete"] and (omission["missing"], omission["unregistered"]) == (1, 0)
    swapped = audited(cases, swapped_trace, swapped_manifest)
    assert not swapped["complete"] and (swapped["missing"], swapped["unregistered"]) == (1, 1)
    assert swapped["enrolled"] == swapped["captured"] == len(enrolled)
    late_record = {**cases[0], "eligible_at": stamp(START + timedelta(milliseconds=25))}
    late = audited([late_record, *cases[1:]], trace, manifest)
    assert not late["complete"] and late["lateRegistration"] == 1
    assert late["missing"] == late["unregistered"] == 0
    for view in (trace, missing_trace, swapped_trace):
        score = evaluate(BytesIO(view), policy_from(POLICY))
        assert score["passedMetricGates"] and not score["eligiblePendingSourceVerification"]
    duplicate = rejected([*cases, cases[0]], trace, manifest, "Duplicate upstream event")
    changed_comparator = document({**json.loads(manifest), "reference_sha256": "8" * 64})
    comparator = rejected(cases, trace, changed_comparator, "different capture")
    modified = trace.replace(b'"rtm_probability":0.1', b'"rtm_probability":0.2', 1)
    tamper = rejected(cases, modified, manifest, "trace bytes")
    identifiers = (*SCOPES, *(row["event"] for row in cases), json.loads(trace.splitlines()[1])["event"])
    assert all(item.encode("ascii") not in document(full) for item in identifiers)
    print(json.dumps({"run": 277, "decision": "keep", "sourceKind": "fixture", "customerEvidence": False,
                      "full": full, "missing": omission, "sameCountReplacement": swapped,
                      "lateRegistration": late, "metricGatesPassedDespiteOmissionOrReplacement": True,
                      "duplicateRejected": duplicate, "changedComparatorRejected": comparator,
                      "alteredTraceRejected": tamper, "aggregateOnly": True}, indent=2))


if __name__ == "__main__":
    main()
