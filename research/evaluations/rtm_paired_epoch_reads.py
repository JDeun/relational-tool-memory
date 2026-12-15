"""Replicate read latency while alternating requests against the same ledger."""

import argparse
import json
import os
import secrets
import subprocess
import sys
from contextlib import closing, contextmanager
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, sleep

from rtm_indexed_epoch_reads import (
    BASE,
    LARGE,
    SIZES,
    SMALL,
    append_fixture_history,
    request,
    timings,
)
from rtm_schema_release import Client, new_port, serve
from rtm_schema_typed_execution import provider_db
from rtm_schema_typed_temporal import (
    FAULTS,
    SCOPES,
    declaration,
    finish,
    prepare,
    providers,
)
from rtm_typed_failure_training import digest

RUN = 516
WINDOWS = 3
SAMPLES = 600
VARIANTS = ("base", "candidate")


@contextmanager
def serve_release(directory, release, variant, options, database, executor):
    port = new_port()
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join((str(release), str(release / "research/runtime"),
                                               environment.get("PYTHONPATH", "")))
    command = (sys.executable, "-m", "rtm_service", "serve", *options, "--db", str(database), "--port", str(port),
               "--token-file", str(directory / "viewer"), "--executor-token-file", str(directory / "executor"))
    log = directory / f"{variant}.log"
    with log.open("w") as output:
        process = subprocess.Popen(command, cwd=release, env=environment, stdout=output, stderr=output)
        client = Client(port, executor, timeout=15)
        try:
            deadline = monotonic() + 180
            while monotonic() < deadline and process.poll() is None:
                try:
                    if client.request("GET", "/readyz", auth=False) == (200, {"ready": True}):
                        break
                except (OSError, TimeoutError):
                    pass
                sleep(.05)
            else:
                raise RuntimeError(log.read_text()[-5000:])
            yield client
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)


def paired(base, candidate):
    clients = {"base": base, "candidate": candidate}
    scopes = tuple(SIZES)
    windows = []
    with (closing(HTTPConnection(base.host, base.port, timeout=15)) as left,
          closing(HTTPConnection(candidate.host, candidate.port, timeout=15)) as right):
        connections = {"base": left, "candidate": right}

        def outcome(arm, scope):
            return request(connections[arm], clients[arm].token, scope, "execution-outcome", 4)

        for window in range(WINDOWS):
            summaries = {}
            for offset in range(len(scopes)):
                scope = scopes[(window + offset) % len(scopes)]
                expected = outcome("base", scope)
                assert expected == outcome("candidate", scope) and expected["failure_code"] == "limit"
                samples = {arm: [] for arm in VARIANTS}
                for index in range(-24, SAMPLES):
                    order = VARIANTS if (index + window + offset) % 2 == 0 else VARIANTS[::-1]
                    for arm in order:
                        start = perf_counter()
                        value = outcome(arm, scope)
                        elapsed = (perf_counter() - start) * 1000
                        assert value == expected
                        if index >= 0:
                            samples[arm].append(elapsed)
                summaries[scope] = {arm: timings(values) for arm, values in samples.items()}
            windows.append(summaries)
            print(json.dumps({"window": window + 1, "p95Ms": {scope: {arm: data["p95Ms"] for arm, data in arms.items()}
                                                              for scope, arms in summaries.items()}}), file=sys.stderr, flush=True)
    return windows


def passes(window):
    large, small = window[LARGE], window[SMALL]
    return (large["candidate"]["p95Ms"] <= min(15, large["base"]["p95Ms"] / 3)
            and small["candidate"]["p95Ms"] - small["base"]["p95Ms"] <= 1)


def run(base_dir, candidate_dir, base_release, candidate_release, checkpoint, weights):
    assert base_release == BASE
    with TemporaryDirectory(prefix="rtm-paired-epoch-") as directory:
        root = Path(directory)
        provider, database, manifest = root / "provider.db", root / "ledger.db", root / "scopes.json"
        provider_db(provider, scopes={scope: SCOPES[scope] for scope in SIZES}, faults=FAULTS)
        manifest.write_text(json.dumps({"scopes": [declaration(scope) for scope in SIZES]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        options = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest),
                   *(arg for scope in SIZES for arg in ("--versioned-execution-scope", scope)))
        with providers(provider) as tools, serve(root, options, database, viewer, executor, startup_timeout=180) as (_, _, writer):
            poses = {scope: prepare(writer, tools, provider, scope) for scope in SIZES}
            for scope in SIZES:
                finish(writer, tools, provider, scope, poses[scope])
        fixtures = append_fixture_history(database)
        with (serve_release(root, base_dir, "base", options, database, executor) as base,
              serve_release(root, candidate_dir, "candidate", options, database, executor) as candidate):
            windows = paired(base, candidate)
    return {"run": RUN, "baseRelease": base_release, "candidateRelease": candidate_release,
            "weightsSha256": digest(weights), "fixtures": fixtures, "samplesPerWindowAndArm": SAMPLES,
            "windows": windows, "accepted": all(map(passes, windows))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True, type=Path)
    parser.add_argument("--candidate-dir", required=True, type=Path)
    parser.add_argument("--base-release", required=True)
    parser.add_argument("--candidate-release", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.base_dir, args.candidate_dir, args.base_release, args.candidate_release, args.checkpoint, args.weights),
                     indent=2, sort_keys=True))
