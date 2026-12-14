"""Replay time-local field acceptance failures without customer data."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json

from rtm_field_readiness import STAMP, WINDOW, evaluate, policy_from
from rtm_field_readiness_fixture import POLICY


START = datetime(2026, 1, 1, tzinfo=timezone.utc)
GATE = {"start": "2026-01-01T00:00:00Z", "window_seconds": 3600,
        "windows": 3, "minimum_labels": 24, "maximum_brier_regression": .02}
HEADER = {"schema": STAMP, "source_kind": "fixture", "release_commit": "a" * 40}


def utc(time):
    return time.isoformat().replace("+00:00", "Z")


def identity(value):
    return sha256(value.encode()).hexdigest()


def row(group, index):
    prediction = START + timedelta(hours=group, seconds=30*index)
    # The result of the first request in a window is confirmed in the following window.
    outcome = prediction + timedelta(seconds=3700 if index == 0 else 3)
    truth = (index // 2 + group) % 2
    return {"scope": identity(f"scope-{index % 2}"), "event": identity(f"result-{group}-{index}"),
            "prediction_at": utc(prediction), "outcome_at": utc(outcome), "outcome": truth,
            "status": "predicted", "reference_probability": .5, "rtm_probability": (.1, .9)[truth],
            "elapsed_ms": 18}


def evaluate_case(rows, *, windows):
    encoded = b"".join(json.dumps(item).encode() + b"\n" for item in (HEADER, *rows))
    policy = {**POLICY, WINDOW: GATE} if windows else POLICY
    return evaluate(BytesIO(encoded), policy_from(policy))


def main():
    groups = [[row(group, index) for index in range(48)] for group in range(3)]
    first, second, third = groups
    all_rows = first + second + third
    no_middle = first + third
    thin = first + second[:8] + third
    slow = first + [{**second[0], "elapsed_ms": 200}] + second[1:] + third
    errors = first + [{**item, "rtm_probability": None, "status": "error"} for item in second[:3]] + second[3:] + third
    regressed = first + second + [{**item, "rtm_probability": (.6, .4)[item["outcome"]]} for item in third]
    healthy = evaluate_case(all_rows, windows=True)
    assert healthy["passedMetricGates"] and not healthy["eligiblePendingSourceVerification"]
    summaries = {}
    for name, rows, gate in (("missing_middle", no_middle, "windowsPresent"), ("small_window", thin, "windowsLabeled"),
                             ("local_latency", slow, "windowsSLA"), ("local_errors", errors, "windowsSLA"),
                             ("local_brier_regression", regressed, "windowsBrier")):
        old, guarded = (evaluate_case(rows, windows=windows) for windows in (False, True))
        assert old["passedMetricGates"] and not guarded["passedMetricGates"] and not guarded["gates"][gate]
        summaries[name] = {"previous_passed": True, "failed_window_gate": gate, "field_windows": guarded["fieldWindows"]}
    legacy = evaluate_case(all_rows, windows=False)
    assert all(healthy[key] == legacy[key] for key in (
        "tracesSha256", "cases", "labeled", "scopes", "pooledBrier", "scopeBalancedBrier", "p95Ms", "p99Ms"))
    for prediction, outcome in (("2025-12-31T23:59:59Z", "2026-01-01T00:00:01Z"),
                                ("2026-01-01T03:00:00Z", "2026-01-01T03:00:03Z")):
        try:
            evaluate_case([{**all_rows[0], "prediction_at": prediction, "outcome_at": outcome}, *all_rows[1:]],
                          windows=True)
        except ValueError as exc:
            assert "outside the registered field windows" in str(exc)
        else:
            raise AssertionError("Outside prediction accepted.")
    assert healthy["fieldWindows"]["minimumObservedLabels"] == 48
    serialized = json.dumps(healthy)
    assert all(item["event"] not in serialized and item["scope"] not in serialized for item in all_rows)
    print(json.dumps({"run": 269, "decision": "keep", "customer_evidence": False, "normal": healthy,
                      "adverse": summaries, "outside_rejected": True, "legacy_metrics_preserved": True}, indent=2))


if __name__ == "__main__":
    main()
