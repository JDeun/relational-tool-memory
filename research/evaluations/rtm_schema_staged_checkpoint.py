import argparse
import json
from pathlib import Path
import secrets
import signal
import sys
from time import monotonic

from rtm_schema_container_soak import assert_calibration, container, docker, staged_model, volume_for
from rtm_schema_release import append, deployment_fixture, responses, train
from rtm_schema_transports import http_endpoint, mcp_endpoint


FILE = Path(__file__).resolve().parents[1] / "results" / "rtm-autoresearch-229.json"
def evaluate(image, checkpoint, *, durable_cache):
    with staged_model(image, checkpoint) as (model, size, staging), http_endpoint() as http, mcp_endpoint() as mcp:
        cases, manifest = deployment_fixture(http, mcp)
        read_token, write_token = secrets.token_hex(32), secrets.token_hex(32)
        with volume_for(image, manifest, read_token, write_token) as database:
            with container(image, database, checkpoint, read_token, write_token, checkpoint_volume=model,
                           ready_limit=120 if durable_cache else 90) as (name, read, write, startup):
                if durable_cache:
                    assert_calibration(name, "computed")
                trained = {scope: train(read, write, scope, *setup) for scope, setup in cases.items()}
                expected = responses(read, cases, trained)
                docker("kill", "--signal", "KILL", name)
                assert docker("inspect", name, "--format", "{{.State.ExitCode}}") == "137"
            print(f"Initial container ready in {startup:.2f}s; testing crash recovery.", flush=True, file=sys.stderr)
            with container(image, database, checkpoint, read_token, write_token, checkpoint_volume=model,
                           ready_limit=60 if durable_cache else 90) as (name, read, write, recovery):
                if durable_cache:
                    assert_calibration(name, "restored")
                assert responses(read, cases, trained) == expected
                for scope, (receipt, _, _) in trained.items():
                    saved = append(write, scope, receipt, expected=200)
                    assert saved == {"revision": receipt["expected_revision"] + 1, "replayed": True}
    return {"stagingSeconds": staging, "checkpointBytes": size, "startupSeconds": startup, "recoverySeconds": recovery,
            "readOnlyCheckpoint": True, "realProbeAndKillRecoveryExact": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    candidates = parser.add_mutually_exclusive_group()
    candidates.add_argument("--single-warmup", action="store_true")
    candidates.add_argument("--durable-cache", action="store_true")
    args = parser.parse_args()
    signal.alarm(420)
    began = monotonic()
    previous = json.loads(FILE.read_text())
    image_id = json.loads(docker("image", "inspect", args.image))[0]["Id"]
    if not (args.single_warmup or args.durable_cache):
        assert image_id == previous["containerImage"], "Expected the exact workload image from run 229."
    measured = evaluate(args.image, args.checkpoint, durable_cache=args.durable_cache)
    if args.durable_cache:
        measured.update(initialCalibration="computed", restartCalibration="restored")
    limit = 75 if args.single_warmup else min(60, 0.8 * previous["recoverySeconds"])
    startup_limit = 120 if args.durable_cache else 75 if args.single_warmup else 60
    passed = measured["startupSeconds"] <= startup_limit and measured["recoverySeconds"] <= limit
    print(json.dumps({"run": 235 if args.durable_cache else 233 if args.single_warmup else 231, "seconds": monotonic() - began,
                      "decision": "keep" if passed else "discard",
                      "containerImage": image_id, "baselineRecoverySeconds": previous["recoverySeconds"], **measured}, indent=2))


if __name__ == "__main__":
    main()
