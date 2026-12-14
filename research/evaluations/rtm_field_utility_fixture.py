"""Exercise commercial comparison gaps using clearly marked fixture records."""

from datetime import datetime, timedelta, timezone
from fractions import Fraction
from io import BytesIO
from itertools import product
import json
from math import isclose

from rtm_field_attestation import COHORT_SCHEMA, admit
from rtm_field_attestation_fixture import digest as digest_bytes, dump, encoding, signatures_for
from rtm_field_cohort import SCHEMA as REGISTER_SCHEMA
from rtm_field_readiness import EXTERNAL_DISPATCH_COMPARISON, PAIRED_STAMP, PAIRED_UTILITY, WINDOW, evaluate, policy_from
from rtm_field_readiness_fixture import POLICY, digest
from rtm_field_trace_join import pseudonym


HEADER = {"schema": PAIRED_STAMP, "source_kind": "fixture", "release_commit": "a"*40,
          "comparison": EXTERNAL_DISPATCH_COMPARISON}
SIGNED_POLICY = {**POLICY, PAIRED_UTILITY: {"minimum_paired_label_rate": .8, "minimum_paired_labels_per_scope": 8}}


def stamp(instant):
    return instant.isoformat().replace("+00:00", "Z")


def rows(name):
    result = []
    for index in range(40):
        actual = index % 2
        instant = datetime(2026, 2, 1, tzinfo=timezone.utc) + timedelta(seconds=index)
        forecast, reference = (.1, .9)[actual], (.45, .55)[actual]
        status, report_version = "completed", digest(f"{index}-version")
        seen_at = stamp(instant + timedelta(seconds=2))
        if name == "selective_reference":
            reference = (.05, .95)[actual] if index % 20 < 3 else None
        elif name == "missing_outcomes":
            forecast, reference = (.26, .74)[actual], (.32, .68)[actual]
            if index % 20 == 19:
                actual, forecast, reference, status, report_version = None, .95, .05, "unverified", None
        elif name == "policy_conflicts" and index % 20 >= 18:
            actual, forecast, reference = None, .95, .05
            status, report_version = "policy_changed", digest(f"{index}-different-version")
        result.append({"event": digest(f"{index}-event"), "scope": digest(f"{index // 20}-scope"),
                       "prediction_at": stamp(instant), "outcome_at": seen_at if actual is not None else None,
                       "outcome": actual, "status": "predicted", "rtm_probability": forecast,
                       "reference_probability": reference, "elapsed_ms": 18,
                       "pair": {"candidate_status": "structural", "revision": 7,
                                "reference_status": "abstained" if reference is None else "predicted"},
                       "execution": {"status": status, "policy_version": digest(f"{index}-version"),
                                     "reported_version": report_version, "reported_at": seen_at,
                                     "dispatch_at": stamp(instant + timedelta(seconds=1))}})
    return result


def score(cases, policy=POLICY):
    return evaluate(BytesIO(encoding((HEADER, *cases))), policy_from(policy))


def reproduce():
    summary = {}
    for name in ("selective_reference", "missing_outcomes", "policy_conflicts"):
        result = score(rows(name))
        assert result["passedMetricGates"] and not result["eligiblePendingSourceVerification"], result
        summary[name] = {"existingGatesPassed": True, "rates": result["rates"],
                         "comparisonForecasts": result["referenceResponses"],
                         "pooledBrier": result["pooledBrier"], "executionResponses": result["executionResponses"]}
    return {"run": 406, "reproduced": True, "scenarios": summary, "approvedCustomerCases": 0}


def exact_completion_bounds(cases):
    eligible = [row for row in cases if row["execution"]["status"] != "policy_changed"]
    missing = sum(row["outcome"] is None for row in eligible)
    imputations = []
    for assignment in product((0, 1), repeat=missing):
        labels = iter(assignment)
        total = Fraction(0)
        for row in eligible:
            truth = next(labels) if row["outcome"] is None else row["outcome"]
            candidate = Fraction(str(.5 if row["rtm_probability"] is None else row["rtm_probability"]))
            reference = Fraction(str(.5 if row["reference_probability"] is None else row["reference_probability"]))
            total += (reference-truth)**2 - (candidate-truth)**2
        imputations.append(total/len(eligible))
    return min(imputations), max(imputations)


def signed_trial(cases, policy, *, source="fixture", check_tampering=False):
    key = b"q"*32
    header = {**HEADER, "source_kind": source}
    binding = {**{field: value for field, value in header.items() if field != "schema"},
               "capture": "9"*64, "reference_sha256": "d"*64}
    registered, trace_rows = [], []
    for index, row in enumerate(cases):
        scope, event = f"scope-{index // 20}", row["event"]
        registered.append({"scope": scope, "event": event, "eligible_at": row["prediction_at"]})
        trace_rows.append({**row, "event": pseudonym(key, binding["capture"], "event", scope, event),
                           "scope": pseudonym(key, binding["capture"], "scope", scope)})
    trace = encoding((header, *trace_rows))
    roster = encoding(({**binding, "schema": REGISTER_SCHEMA}, *registered))
    capture = dump({**binding, "tracesSha256": digest_bytes(trace), "cases": len(cases),
                   "labeled": sum(row["outcome"] is not None for row in cases)})
    policy_bytes = dump(policy)
    trust = {field: value for field, value in binding.items() if field != "source_kind"}
    trust["policy_sha256"] = digest_bytes(policy_bytes)
    instant = datetime(2026, 2, 1, tzinfo=timezone.utc)
    approval = {"schema": COHORT_SCHEMA, "capture_sha256": digest_bytes(capture),
                "policy_sha256": trust["policy_sha256"], "cohort_sha256": digest_bytes(roster),
                "approved_at": "2026-02-01T00:00:00Z", "expires_at": "2026-02-02T00:00:00Z"}
    signed = signatures_for(binding["capture"], {"main": approval})
    keys = signed["owner"], signed["reviewer"]

    def verify(data):
        return admit(BytesIO(trace), data, capture, dump(approval), signed["envelopes"]["main"], trust, keys,
                     instant, cohort=BytesIO(roster), pseudonym_key=key)

    if check_tampering:
        changed = {**policy, PAIRED_UTILITY: {**policy[PAIRED_UTILITY], "minimum_paired_label_rate": .1}}
        try:
            verify(dump(changed))
        except ValueError as exc:
            assert "policy" in str(exc)
        else:
            raise AssertionError("The unsigned change to minimum paired label coverage was accepted.")
    return verify(policy_bytes)


def verify_utility():
    reports = {name: score(rows(name), SIGNED_POLICY) for name in (
        "selective_reference", "missing_outcomes", "policy_conflicts")}
    selective = reports["selective_reference"]
    assert not selective["passedMetricGates"] and not selective["gates"]["pairedLabelRate"]
    assert not selective["gates"]["pairedScopeLabels"] and not selective["gates"]["pairedBrierGain"]
    missing = reports["missing_outcomes"]
    assert not missing["passedMetricGates"] and missing["gates"]["pairedBrierGain"] and not missing["gates"]["boundedBrierGain"]
    positive = reports["policy_conflicts"]
    assert positive["passedMetricGates"] and positive["pairedUtility"]["eligible"] == 36
    assert positive["pairedUtility"]["excludedPolicyConflicts"] == 4 and positive["rates"]["labels"] == .9
    for name, report in reports.items():
        expected = exact_completion_bounds(rows(name))
        bounds = report["pairedUtility"]["pooledGainBounds"]
        assert isclose(bounds["lower"], expected[0], abs_tol=1e-12) and isclose(bounds["upper"], expected[1], abs_tol=1e-12)

    windows = rows("missing_outcomes")
    first = windows[19]
    first.update(outcome=1, outcome_at=first["execution"]["reported_at"], rtm_probability=.74, reference_probability=.68)
    first["execution"].update(status="completed", reported_version=first["execution"]["policy_version"])
    second = windows[38]
    second.update(outcome=None, outcome_at=None, rtm_probability=.95, reference_probability=.05)
    second["execution"].update(status="unverified", reported_version=None)
    window_policy = {**SIGNED_POLICY, "maximum_error_rate": .1, WINDOW: {
        "start": "2026-02-01T00:00:00Z", "window_seconds": 20, "windows": 2, "minimum_labels": 18,
        "maximum_brier_regression": .02}}
    local = score(windows, window_policy)
    assert local["gates"]["windowsSLA"] and local["gates"]["windowsBrier"] and not local["gates"]["windowsBoundedBrier"]
    signed = {name: signed_trial(rows(name), SIGNED_POLICY, check_tampering=True) for name in reports}
    assert all(report["signedReviewVerified"] and report["cohortVerified"] and not report["passedAttestedFieldGate"]
               for report in signed.values())
    assert {name: result["passedMetricGates"] for name, result in signed.items()} == {
        "selective_reference": False, "missing_outcomes": False, "policy_conflicts": True}
    assert signed["policy_conflicts"]["pairedUtility"] == positive["pairedUtility"]
    skew = rows("policy_conflicts")
    for sample in skew[:4]:
        sample["reference_probability"] = None
        sample["pair"]["reference_status"] = "abstained"
    by_scope = score(skew, SIGNED_POLICY)
    assert by_scope["gates"]["pairedLabelRate"] and by_scope["gates"]["pairedScopeLabels"]
    assert not by_scope["gates"]["pairedScopeRate"] and not by_scope["passedMetricGates"]
    # Use a source-tag simulation only to exercise the admission branch. No customer data is present.
    candidate_source = "customer-shadow"
    old = signed_trial(rows("policy_conflicts"), POLICY, source=candidate_source)
    new = signed_trial(rows("policy_conflicts"), SIGNED_POLICY, source=candidate_source)
    assert old["passedMetricGates"] and not old["passedAttestedFieldGate"]
    assert new["passedMetricGates"] and new["passedAttestedFieldGate"]
    return {"run": 407, "accepted": True, "admission": signed,
            "window": {"gates": local["gates"], "utility": local["pairedUtility"]},
            "scopeSkewRejected": True, "simulatedSourceRequiresPairedPolicy": True,
            "exactCompletionBoundsVerified": True, "unsignedPolicyChangeRejected": True, "approvedCustomerCases": 0}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--utility", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify_utility() if args.utility else reproduce(), indent=2, allow_nan=False))
