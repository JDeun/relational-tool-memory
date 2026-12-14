"""Exercise commercial comparison gaps using clearly marked fixture records."""

from datetime import datetime, timedelta, timezone
from io import BytesIO
import json

from rtm_field_attestation_fixture import encoding
from rtm_field_readiness import EXTERNAL_DISPATCH_COMPARISON, PAIRED_STAMP, evaluate, policy_from
from rtm_field_readiness_fixture import POLICY, digest


HEADER = {"schema": PAIRED_STAMP, "source_kind": "fixture", "release_commit": "a"*40,
          "comparison": EXTERNAL_DISPATCH_COMPARISON}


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


if __name__ == "__main__":
    print(json.dumps(reproduce(), indent=2, allow_nan=False))
