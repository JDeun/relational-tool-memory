"""Exercise field metric gates without presenting fixture data as customer evidence."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json

from rtm_field_readiness import STAMP, evaluate, policy_from


POLICY = {"minimum_cases": 24, "minimum_scopes": 2, "minimum_labels_per_scope": 8, "minimum_window_seconds": 20,
          "minimum_label_rate": 0.9, "minimum_forecast_rate": 0.8, "maximum_error_rate": 0.05,
          "minimum_brier_gain": 0.025, "maximum_scope_brier_regression": 0.02,
          "maximum_p95_ms": 100, "maximum_p99_ms": 150}


def digest(value):
    return sha256(value.encode()).hexdigest()


def fixture():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    cases = []
    for i in range(24):
        actual = i % 2
        at = start + timedelta(seconds=i)
        cases.append({"event": digest(f"fixture-{i}"), "scope": digest(f"scope-{i // 12}"),
                      "prediction_at": at.isoformat().replace("+00:00", "Z"),
                      "outcome_at": (at + timedelta(seconds=2)).isoformat().replace("+00:00", "Z"),
                      "outcome": actual, "status": "predicted", "rtm_probability": (0.1, 0.9)[actual],
                      "reference_probability": (0.45, 0.55)[actual], "elapsed_ms": 20 + i})
    return cases


def assess(cases):
    header = {"schema": STAMP, "source_kind": "fixture", "release_commit": "a" * 40}
    encoded = b"".join(json.dumps(item).encode() + b"\n" for item in (header, *cases))
    output = evaluate(BytesIO(encoded), policy_from(POLICY))
    assert output["tracesSha256"] == sha256(encoded).hexdigest()
    return output


def rejected(cases, expected):
    try:
        assess(cases)
    except ValueError as exc:
        assert expected in str(exc)
        return True
    raise AssertionError("Expected to reject an invalid trace.")


def main():
    base = fixture()
    healthy = assess(base)
    assert healthy["passedMetricGates"] and not healthy["eligiblePendingSourceVerification"]
    latency = assess([{**case, "elapsed_ms": 800} for case in base])
    assert not latency["gates"]["p95"] and not latency["gates"]["p99"]
    errors = assess([{**case, "status": "error", "rtm_probability": None} if i < 4 else case
                     for i, case in enumerate(base)])
    assert not errors["gates"]["errorRate"]
    scope = assess([{**case, "rtm_probability": (0.53, 0.47)[case["outcome"]]} if i >= 12 else case
                    for i, case in enumerate(base)])
    assert scope["gates"]["pooledBrier"] and not scope["gates"]["worstScope"]
    incomplete = assess([{**case, "outcome": None, "outcome_at": None} if i >= 12 else case
                         for i, case in enumerate(base)])
    assert not incomplete["gates"]["labelRate"] and not incomplete["gates"]["scopeLabels"]
    duplicate = rejected([*base, base[0]], "Repeated pseudonymous event")
    late = rejected([{**base[0], "prediction_at": base[0]["outcome_at"]}, *base[1:]], "precede the measured outcome")
    print(json.dumps({"run": 254, "decision": "keep", "sourceKind": "fixture", "customerEvidence": False,
                     "healthyMetricGates": healthy["passedMetricGates"], "rejectedLatency": not latency["passedMetricGates"],
                     "rejectedErrors": not errors["passedMetricGates"], "rejectedScopeRegression": not scope["passedMetricGates"],
                     "rejectedMissingLabels": not incomplete["passedMetricGates"], "duplicateRejected": duplicate,
                     "lateForecastRejected": late}, indent=2))


if __name__ == "__main__":
    main()
