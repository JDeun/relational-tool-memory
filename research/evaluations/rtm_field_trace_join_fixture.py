"""Validate that field trace assembly preserves every controlled prediction attempt."""

from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from rtm_field_readiness import evaluate, policy_from
from rtm_field_readiness_fixture import POLICY
from rtm_field_trace_join import OUTCOMES, PREDICTIONS, publish


KEY = b"fixture-only-private-key-32bytes"


def format_time(dt):
    return dt.isoformat().replace("+00:00", "Z")


def rows():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    predictions, outcomes = [], []
    for scope in ("controlled-a", "controlled-b"):
        for i in range(60):
            at = start + timedelta(seconds=i)
            identity = {"scope": scope, "event": f"private-execution-{i}"}
            status = "abstained" if i < 6 else "error" if i < 9 else "predicted"
            result = i % 2
            predictions.append({**identity, "status": status, "prediction_at": format_time(at), "elapsed_ms": 10 + i,
                                "rtm_probability": (0.1, 0.9)[result] if status == "predicted" else None,
                                "reference_probability": 0.5})
            if i % 10 != 0:
                outcomes.append({**identity, "outcome_at": format_time(at + timedelta(seconds=3)), "outcome": result})
    return predictions, outcomes


def export(schema, rows, capture):
    header = {"schema": schema, "source_kind": "fixture", "release_commit": "a" * 40, "capture": capture}
    return BytesIO(b"".join(json.dumps(item).encode() + b"\n" for item in (header, *rows)))


def build(pred, observed, location, *, key=KEY, capture="b" * 64, outcome_capture=None):
    publish(export(PREDICTIONS, pred, capture), export(OUTCOMES, observed, outcome_capture or capture), location, key)


def event_ids(payload):
    return {json.loads(line)["event"] for line in payload.splitlines()[1:]}


def main():
    predictions, outcomes = rows()
    with TemporaryDirectory() as temp:
        root = Path(temp)
        path = root / "paired.jsonl"
        build(predictions, outcomes, path)
        result = path.read_bytes()
        assert path.stat().st_mode & 0o777 == 0o600
        assert b"private-execution-" not in result and b"controlled-" not in result
        report = evaluate(BytesIO(result), policy_from(POLICY))
        assert (report["cases"], report["scopes"], report["labeled"]) == (120, 2, 108)
        assert report["responses"] == {"abstained": 12, "error": 6, "predicted": 102}
        assert not report["eligiblePendingSourceVerification"]
        expected_brier = (8 * .25 + 46 * .01) / 54
        for key in ("pooledBrier", "scopeBalancedBrier"):
            assert report[key]["reference"] == .25 and isclose(report[key]["rtm"], expected_brier)

        shuffled = root / "reversed.jsonl"
        build(predictions, list(reversed(outcomes)), shuffled)
        assert shuffled.read_bytes() == result
        changed_key, changed_capture = root / "other-key.jsonl", root / "other-capture.jsonl"
        build(predictions, outcomes, changed_key, key=b"k" * 32)
        build(predictions, outcomes, changed_capture, capture="c" * 64)
        assert event_ids(result).isdisjoint(event_ids(changed_key.read_bytes()))
        assert event_ids(result).isdisjoint(event_ids(changed_capture.read_bytes()))

        tests = {
            "wrong_capture": (predictions, outcomes, {"outcome_capture": "d" * 64}, "same capture"),
            "duplicate_prediction": ([*predictions, predictions[0]], outcomes, {}, "Duplicate prediction"),
            "duplicate_outcome": (predictions, [*outcomes, outcomes[0]], {}, "Duplicate outcome"),
            "orphaned_outcome": (predictions, [{**outcomes[0], "event": "unmatched"}], {}, "no matching"),
            "late_prediction": (predictions, [{**outcomes[0], "outcome_at": predictions[1]["prediction_at"]}],
                                {}, "outcome order"),
            "short_key": (predictions, outcomes, {"key": b"x"}, "32-byte"),
        }
        for name, (before, after, kwargs, failure) in tests.items():
            rejected = root / name
            try:
                build(before, after, rejected, **kwargs)
            except ValueError as exc:
                assert failure in str(exc)
            else:
                raise AssertionError(f"Accepted invalid fixture {name}.")
            assert not rejected.exists() and not list(root.glob(".rtm-field-*"))

        try:
            build(predictions, outcomes, path, key=b"k" * 32)
        except FileExistsError:
            assert path.read_bytes() == result
        else:
            raise AssertionError("Overwrote a published trace.")
        assert not list(root.glob(".rtm-field-*"))
    print(json.dumps({"run": 259, "decision": "keep", "source_kind": "fixture", "customer_evidence": False,
                      "report": report, "negative_cases": list(tests), "existing_output_preserved": True,
                      "stable_under_label_reordering": True, "identifiers_separated_by_key_and_capture": True},
                     indent=2))


if __name__ == "__main__":
    main()
