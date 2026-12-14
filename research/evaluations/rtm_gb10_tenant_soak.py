"""Measure independently provisioned RTM services through a sustained fault trial."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
from math import ceil
from pathlib import Path
import secrets
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from rtm_field_readiness import evaluate, policy_from, quantiles
from rtm_field_readiness_fixture import POLICY
from rtm_model.tool_schema import ToolSchema
from rtm_schema_container_soak import DATABASE, VOLUME, container, docker, staged_model, volume_for
from rtm_schema_release import API
from rtm_service.shadow import stamp
from rtm_shadow_linux import SCHEMA, SCOPES, forecast, initialize, lock_challenge, outcome_tool, read_traffic
from rtm_shadow_linux import request, seed_shadow, take_export, write_forecast
from test_rtm_service import Client


DURATION = 900
CUT = 420
LAST_SAMPLE = DURATION - 3
CONTROL_LIMITS = {"parcel-one": 29, "parcel-two": 11, "parcel-three": 17}
SHADOW_OPTIONS = ("--shadow-config", f"{VOLUME}/shadow.json")


def scoped_clients(reader, predictor_token, observer_token):
    return Client(reader.port, predictor_token, timeout=12), Client(reader.port, observer_token, timeout=12)


def check_read(reader, sample):
    route, body, expected = sample
    assert reader.request("POST", route, json.loads(body)) == (200, expected)


def isolation(schema, primary, control, a_predictor, b_predictor, a_expected, b_expected):
    scoped = "parcel-one", 22
    a_route, body, a_forecast = a_expected[scoped]
    b_route, _, b_forecast = b_expected[scoped]
    assert a_route == b_route and a_forecast != b_forecast
    for legitimate, other, predictor in ((primary, control, a_predictor), (control, primary, b_predictor)):
        assert Client(legitimate.port, other.token).request("POST", a_route, json.loads(body))[0] == 401
        assert Client(other.port, predictor.token).request("POST", f"{API}/{scoped[0]}/shadow-forecast",
                                                           request(schema, "cross-role", 22, 500_000))[0] == 401


def capture(predictor, observer, observe, schema, origin, first, end, limits):
    names = tuple(limits)
    last = None
    for slot in range(first, end):
        sleep(max(0, origin + slot + 0.25 - monotonic()))
        last = write_forecast(predictor, observer, observe, schema, names[slot % len(names)], slot,
                              lose_label=slot in {151, 700}, limits=limits)
    assert last is not None
    return last, end-first


def start_readers(pool, reader, expected, start, duration):
    return [pool.submit(read_traffic, reader, expected, start, index, duration=duration) for index in range(4)]


def completed_rows(readers):
    return [row for reader in readers for row in reader.result()]


def reads_metrics(rows):
    successful = [row for row in rows if row[0] == 200]
    p95, p99 = quantiles([row[2] for row in successful])
    return {"requests": len(rows), "errors": len(rows)-len(successful),
            "incorrect": sum(not row[1] for row in successful), "p95_ms": p95, "p99_ms": p99}


def scored(trace, meta, policy, expected_count):
    with trace.open("rb") as source:
        report = evaluate(source, policy)
    assert (meta["tracesSha256"], meta["cases"], meta["labeled"]) == (
        report["tracesSha256"], report["cases"], report["labeled"])
    assert report["cases"] == expected_count and report["labeled"] == expected_count-2
    return report


def events(path):
    with path.open("rb") as lines:
        next(lines)
        return {json.loads(line)["event"] for line in lines}


def audit(image, volume, model):
    result = docker("run", "--rm", "--network", "none", "-v", f"{volume}:{VOLUME}", "-v", f"{model}:/opt/model:ro",
                    image, "audit-schema", "--db", DATABASE, "--checkpoint", "/opt/model",
                    "--schema-manifest", f"{VOLUME}/manifest", "--memory-weights",
                    "/app/research/models/rtm-persistent-sparse.safetensors")
    return json.loads(result) == dict.fromkeys(SCOPES, 4)


def exercise(args, directory, model, volumes, credentials, schema):
    a_volume, b_volume = volumes
    a_tokens, b_tokens = credentials
    container_options = {"checkpoint_volume": model, "extra_options": SHADOW_OPTIONS}
    with (container(args.image, b_volume, args.checkpoint, *b_tokens[:2], **container_options) as control,
          outcome_tool(args.image) as b_observe, outcome_tool(args.image) as a_observe,
          ThreadPoolExecutor(max_workers=12) as pool):
        b_name, b_read, b_write, b_startup = control
        b_expected = initialize(b_read, b_write, schema, limits=CONTROL_LIMITS)
        b_predict, b_observe_client = scoped_clients(b_read, *b_tokens[2:])
        with container(args.image, a_volume, args.checkpoint, *a_tokens[:2], **container_options) as primary:
            a_name, a_read, a_write, a_startup = primary
            a_expected = initialize(a_read, a_write, schema)
            a_predict, a_observe_client = scoped_clients(a_read, *a_tokens[2:])
            isolation(schema, a_read, b_read, a_predict, b_predict, a_expected, b_expected)
            anchor = datetime.fromisoformat(b_observe(None))+timedelta(seconds=3)
            start = monotonic()+3
            window = {"start": stamp(anchor), "window_seconds": 180, "windows": 5, "minimum_labels": 140,
                      "maximum_brier_regression": .02}
            policy = policy_from({**POLICY, "minimum_cases": 850, "minimum_scopes": 3,
                                  "minimum_window_seconds": 880, "window_gate": window})
            b_reads = start_readers(pool, b_read, b_expected, start, DURATION)
            b_capture = pool.submit(capture, b_predict, b_observe_client, b_observe, schema, start, 0, LAST_SAMPLE,
                                    CONTROL_LIMITS)
            a_reads = start_readers(pool, a_read, a_expected, start, CUT)
            a_capture = pool.submit(capture, a_predict, a_observe_client, a_observe, schema, start, 0, CUT-3, SCOPES)
            locked = pool.submit(lock_challenge, a_name, a_read, a_predict, a_observe_client, a_observe, schema,
                                 a_expected, start, sequence=10000)
            print("Both tenants started; A will be killed after its first read interval.", file=sys.stderr, flush=True)
            locked.result()
            last, a_first = a_capture.result()
            primary_rows = completed_rows(a_reads)
            before = directory / "a-before.jsonl"
            before_metadata = take_export(a_name, before)
            stopped = monotonic()
            docker("kill", "--signal", "KILL", a_name)
            assert docker("inspect", a_name, "--format", "{{.State.ExitCode}}") == "137"
            check_read(b_read, b_expected["parcel-one", 22])
            print("A killed; B served the isolated forecast while A was down.", file=sys.stderr, flush=True)
        with container(args.image, a_volume, args.checkpoint, *a_tokens[:2], **container_options) as restarted:
            a_name, a_read, _, _ = restarted
            a_predict, a_observe_client = scoped_clients(a_read, *a_tokens[2:])
            check_read(a_read, a_expected["parcel-one", 22])
            scope, attempt, response = last
            assert a_predict.request("POST", f"{API}/{scope}/shadow-forecast", attempt) == (
                200, {**response, "replayed": True})
            restored = directory / "a-restored.jsonl"
            assert take_export(a_name, restored) == before_metadata and restored.read_bytes() == before.read_bytes()
            recovery = monotonic()-stopped
            print(f"A recovered with identical bytes in {recovery:.3f}s; both tenants resumed.", file=sys.stderr, flush=True)
            next_slot = ceil(monotonic()-start)+1
            assert next_slot < CUT+30
            a_reads = start_readers(pool, a_read, a_expected, start+next_slot, DURATION-next_slot)
            a_capture = pool.submit(capture, a_predict, a_observe_client, a_observe, schema, start, next_slot,
                                    LAST_SAMPLE, SCOPES)
            _, a_second = a_capture.result()
            primary_rows.extend(completed_rows(a_reads))
            a_final = directory / "a-final.jsonl"
            a_report = scored(a_final, take_export(a_name, a_final), policy, a_first+a_second+1)
        _, b_count = b_capture.result()
        control_rows = completed_rows(b_reads)
        b_final = directory / "b-final.jsonl"
        b_report = scored(b_final, take_export(b_name, b_final), policy, b_count)
        assert not (events(a_final) & events(b_final))
    return {"startup_seconds": [a_startup, b_startup], "recovery_seconds": recovery,
            "scheduled_fault_read_pause_seconds": next_slot-CUT, "lock_isolated": True,
            "control_answered_while_primary_down": True, "cross_credentials_rejected": True,
            "export_reproduced_after_kill": True, "pseudonymous_sets_disjoint": True,
            "ordinary": {"primary": reads_metrics(primary_rows), "control": reads_metrics(control_rows)},
            "capture": {"primary": a_report, "control": b_report}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--release", required=True)
    args = parser.parse_args()
    started = monotonic()
    schema = ToolSchema(SCHEMA)
    image = json.loads(docker("image", "inspect", args.image))[0]
    assert (image["Os"], image["Architecture"]) == ("linux", "arm64")
    manifest = {"scopes": [{"name": scope, "schema": schema.document, "compound": False,
                            "points": [{"payload": forecast(schema, p)["payload"], "context": {}} for p in range(50)]}
                           for scope in SCOPES]}
    a_tokens, b_tokens = (tuple(secrets.token_hex(24) for _ in range(4)) for _ in range(2))
    with (TemporaryDirectory(prefix="rtm-gb10-tenant-") as temp,
          staged_model(args.image, args.checkpoint) as (model, _, _),
          volume_for(args.image, manifest, *a_tokens[:2]) as a_volume,
          volume_for(args.image, manifest, *b_tokens[:2]) as b_volume):
        seed_shadow(args.image, a_volume, args.release, *a_tokens[2:])
        seed_shadow(args.image, b_volume, args.release, *b_tokens[2:])
        evidence = exercise(args, Path(temp), model, (a_volume, b_volume), (a_tokens, b_tokens), schema)
        exact = all(audit(args.image, volume, model) for volume in (a_volume, b_volume))
    reads = evidence["ordinary"]
    passed = (exact and evidence["recovery_seconds"] <= 30
              and reads["primary"]["requests"] >= 20_000 and reads["control"]["requests"] >= 20_500
              and all(row["errors"] == row["incorrect"] == 0 and row["p95_ms"] <= 100 and row["p99_ms"] <= 150
                      for row in reads.values())
              and all(row["passedMetricGates"] and not row["eligiblePendingSourceVerification"]
                      for row in evidence["capture"].values()))
    print(json.dumps({"run": 283, "decision": "keep" if passed else "discard", "seconds": monotonic()-started,
                      "image": image["Id"], "release_commit": args.release, "relation_ledgers_exact": exact,
                      "approved_customer_cases": 0, **evidence}, indent=2))


if __name__ == "__main__":
    main()
