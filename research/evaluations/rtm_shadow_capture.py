"""Exercise prospective shadow capture through authenticated Qwen and real SQLite outcomes."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import secrets
import select
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from rtm_field_readiness import evaluate, policy_from
from rtm_field_readiness_fixture import POLICY
from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import API, append, event, serve
from rtm_service.ledger import Ledger
from rtm_service.shadow import now_utc, stamp
from rtm_temporal_confirmation import execute
from rtm_temporal_product import open_tool
from test_rtm_service import Client


MARKER = "private-validation-payload-only-in-request"
SCOPES = {"dispatch-alpha": 15, "dispatch-beta": 28, "dispatch-gamma": 10}
OUTSIDE = "registered-outside-capture"
MODEL_LIMIT = 49
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["units", "annotation"],
          "properties": {"units": {"type": "integer", "minimum": 0, "maximum": 200},
                         "annotation": {"type": "string"}}}
REFERENCE = sha256(b"equal-information scope rejection frequency of four recorded training calls").hexdigest()
CRASH = """
import json, signal, sys
from pathlib import Path
from rtm_service.shadow import ShadowCapture
value = json.load(sys.stdin)
capture = ShadowCapture(Path(value['database']), value['configuration'], Path(value['key_file']).read_bytes())
capture.reserve(value['scope'], value['attempt'])
print('reserved', flush=True)
signal.pause()
"""


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def forecast(schema, point, *, schema_digest=None):
    return {"schema_sha256": schema_digest or schema.digest, "context": {},
            "payload": {"units": point, "annotation": MARKER}}


def request(schema, sequence, point, reference, **override):
    return {"event": digest(f"controlled-paired/{sequence}"), "reference_sha256": REFERENCE,
            "reference_ppm": reference, "forecast": forecast(schema, point, **override)}


def evaluate_tool(cap, point):
    with closing(open_tool({"cap": cap, "forbidden": -1})) as tool:
        return execute(tool, point)


def put_label(observer, scope, attempt, cap, *, rejected=None, expected=201, receipt_delay=0):
    point = attempt["forecast"]["payload"]["units"]
    value = evaluate_tool(cap, point) if rejected is None else rejected
    record = {"event": attempt["event"], "outcome_at": stamp(now_utc()), "outcome": value}
    if receipt_delay:
        sleep(receipt_delay)
    status, body = observer.request("POST", f"{API}/{scope}/shadow-outcome", record)
    assert status == expected, (status, body)
    return record


def launch_crash(capture, scope, attempt, key_file, configuration):
    data = {"database": str(capture), "scope": scope, "attempt": attempt, "key_file": str(key_file),
            "configuration": configuration}
    with subprocess.Popen([sys.executable, "-c", CRASH], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as process:
        try:
            assert process.stdin is not None and process.stdout is not None
            process.stdin.write(json.dumps(data))
            process.stdin.close()
            available, _, _ = select.select([process.stdout], [], [], 20)
            assert available and process.stdout.readline().strip() == "reserved"
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
        assert process.returncode == -signal.SIGKILL


def initialize(schema, writer, directory):
    reference = {}
    for scope, cap in SCOPES.items():
        seed = (0, cap, cap + 1, MODEL_LIMIT)
        labels = [evaluate_tool(cap, point) for point in seed]
        for index, (point, label) in enumerate(zip(seed, labels, strict=True)):
            receipt = event(schema, f"seed-{index}", index, "observe", point=point, rejected=label)
            append(writer, scope, receipt)
        reference[scope] = round(1_000_000 * sum(labels) / len(labels))
    ledger = Ledger(directory / "memory.sqlite3")
    return reference, {scope: ledger.get(scope) for scope in (*SCOPES, OUTSIDE)}


def exercise(read, predictor, observer, writer, schema, reference):
    assigned = {}
    replay = pending_label = None
    first = next(iter(SCOPES))
    stub = request(schema, "roles", 12, reference[first])
    assert writer.request("POST", f"{API}/{first}/shadow-forecast", stub)[0] == 401
    assert read.request("POST", f"{API}/{first}/shadow-forecast", stub)[0] == 401
    assert observer.request("POST", f"{API}/{first}/shadow-forecast", stub)[0] == 401
    assert predictor.request("POST", f"{API}/{first}/events", {})[0] == 401
    assert predictor.request("POST", f"{API}/{first}/shadow-outcome", {})[0] == 401
    assert predictor.request("POST", f"{API}/{OUTSIDE}/shadow-forecast", stub)[0] == 404
    assert predictor.request("POST", f"{API}/{first}/shadow-forecast", {**stub, "reference_sha256": "a"*64})[0] == 409
    assert observer.request("POST", f"{API}/{first}/shadow-outcome",
                            {"event": stub["event"], "outcome": 1, "outcome_at": stamp(now_utc())})[0] == 404

    for index, (scope, cap) in enumerate(SCOPES.items()):
        seed = {0, cap, cap + 1, MODEL_LIMIT}
        held = [point for point in range(1, MODEL_LIMIT) if point not in seed and point % 3 == index][:12]
        assert len(held) == 12
        for sequence, point in enumerate(held):
            attempt = request(schema, sequence, point, reference[scope])
            forecast_before = read.request("POST", f"{API}/{scope}/forecast", attempt["forecast"])[1]
            path = f"{API}/{scope}/shadow-forecast"
            status, result = predictor.request("POST", path, attempt)
            assert status == 200 and not result["replayed"]
            for key in ("status", "revision", "probability"):
                assert forecast_before[key] == result[key]
            assigned[scope, attempt["event"]] = result["status"]
            if replay is None:
                code, replayed = predictor.request("POST", path, attempt)
                assert code == 200 and replayed == {**result, "replayed": True}
                assert predictor.request("POST", path, {**attempt, "reference_ppm": 0})[0] == 409
                early = {"event": attempt["event"], "outcome_at": "2025-01-01T00:00:00Z", "outcome": 1}
                assert observer.request("POST", f"{API}/{scope}/shadow-outcome", early)[0] == 409
                receipt = put_label(observer, scope, attempt, cap)
                assert observer.request("POST", f"{API}/{scope}/shadow-outcome", receipt) == (200, {"replayed": True})
                assert observer.request("POST", f"{API}/{scope}/shadow-outcome",
                                        {**receipt, "outcome": 1-receipt["outcome"]})[0] == 409
                replay = scope, attempt, replayed
            elif pending_label is None:
                pending_label = scope, attempt, cap
            else:
                put_label(observer, scope, attempt, cap)
    abstained = request(schema, "outside-grid", 100, reference[first])
    failed = request(schema, "mismatched-schema", 12, reference[first], schema_digest="0"*64)
    for attempt, expected in ((abstained, "abstained"), (failed, "error")):
        status, response = predictor.request("POST", f"{API}/{first}/shadow-forecast", attempt)
        assert status == 200 and response["status"] == expected
        assigned[first, attempt["event"]] = expected
        if expected == "error":
            put_label(observer, first, attempt, SCOPES[first])
    return assigned, replay, pending_label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release", required=True)
    args = parser.parse_args()
    signal.alarm(360)
    start = monotonic()
    schema = ToolSchema(SCHEMA)
    with TemporaryDirectory(prefix="rtm-shadow-validation-") as temp:
        directory = Path(temp)
        memory, capture = directory / "memory.sqlite3", directory / "shadow.sqlite3"
        manifest, options, key_file = (directory / name for name in ("manifest.json", "shadow.json", "key"))
        viewer, executor, predictor_token, observer_token = (secrets.token_hex(24) for _ in range(4))
        config = {"capture": digest("fixture-capture/273"), "release_commit": args.release,
                  "reference_sha256": REFERENCE, "source_kind": "fixture", "scopes": list(SCOPES), "timeout_ms": 3000}
        points = [{"payload": {"units": i, "annotation": "a"*len(MARKER)}, "context": {}}
                  for i in range(MODEL_LIMIT+1)]
        manifest.write_text(json.dumps({"scopes": [{"name": name, "schema": schema.document, "compound": False,
                                                   "points": points} for name in (*SCOPES, OUTSIDE)]}))
        package = {"capture": config, "database": capture.name, "key_file": key_file.name,
                   "prediction_token_file": "predictor", "outcome_token_file": "observer"}
        options.write_text(json.dumps(package))
        key_file.write_bytes(secrets.token_bytes(32))
        for name, value in (("viewer", viewer), ("executor", executor), ("predictor", predictor_token),
                            ("observer", observer_token)):
            (directory / name).write_text(value)
        common = ("--checkpoint", str(args.checkpoint), "--memory-weights", str(args.weights),
                  "--schema-manifest", str(manifest), "--shadow-config", str(options))
        with serve(directory, common, memory, viewer, executor) as (process, read, writer):
            reference, original = initialize(schema, writer, directory)
            predictor, observer = Client(read.port, predictor_token), Client(read.port, observer_token)
            assigned, replay, deferred = exercise(read, predictor, observer, writer, schema, reference)
            process.kill()
            process.wait(timeout=20)
        scope = next(iter(SCOPES))
        abandoned = request(schema, "process-abandoned", 16, reference[scope])
        launch_crash(capture, scope, abandoned, key_file, config)
        with serve(directory, common, memory, viewer, executor) as (_, read, _):
            predictor, observer = Client(read.port, predictor_token), Client(read.port, observer_token)
            scope2, initial, expected = replay
            assert predictor.request("POST", f"{API}/{scope2}/shadow-forecast", initial) == (200, expected)
            status, saved = predictor.request("POST", f"{API}/{scope}/shadow-forecast", abandoned)
            assert status == 200 and saved == {"status": "error", "revision": None, "probability": None, "replayed": True}
            assigned[scope, abandoned["event"]] = "error"
            put_label(observer, scope, abandoned, SCOPES[scope])
            put_label(observer, *deferred)
            ledger = Ledger(memory)
            unchanged = original == {name: ledger.get(name) for name in original}
        trace = directory / "trace.jsonl"
        export = [sys.executable, "-m", "rtm_service", "export-shadow", "--db", str(capture), "--output", str(trace)]
        metadata = json.loads(subprocess.check_output(export, text=True, timeout=30))
        packed = trace.read_bytes()
        recorded = [json.loads(line) for line in packed.splitlines()[1:]]
        assert digest(packed.decode("ascii")) == metadata["tracesSha256"]
        assert len({item["event"] for item in recorded}) == len(recorded) == len(assigned)
        assert sorted(item["status"] for item in recorded) == sorted(assigned.values())
        assert all(secret.encode() not in packed and secret.encode() not in capture.read_bytes()
                   for secret in (MARKER, viewer, executor, predictor_token, observer_token, *SCOPES,
                                  *(item[1] for item in assigned)))
        with trace.open("rb") as file:
            report = evaluate(file, policy_from({**POLICY, "minimum_window_seconds": 1, "maximum_p99_ms": 5000,
                                                "maximum_p95_ms": 5000, "maximum_error_rate": .10}))
    passed = (unchanged and report["cases"] == 39 and report["labeled"] == 38 and report["scopes"] == 3
              and report["responses"] == {"predicted": 36, "abstained": 1, "error": 2}
              and metadata["reference_sha256"] == REFERENCE and not report["eligiblePendingSourceVerification"])
    print(json.dumps({"run": 273, "decision": "keep" if passed else "discard", "seconds": monotonic()-start,
                      "capture": metadata, "field_metrics": report, "original_ledger_unchanged": unchanged,
                      "pre_inference_crash_counted": True, "post_inference_restart_exact": True,
                      "source_and_roles_isolated": True, "raw_values_not_stored": True}, indent=2))


if __name__ == "__main__":
    main()
