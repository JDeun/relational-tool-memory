import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from http.client import HTTPConnection, HTTPException
import json
from math import ceil
from pathlib import Path
import secrets
import signal
from statistics import median
from subprocess import Popen, run, STDOUT
import sys
from time import monotonic, perf_counter, sleep

from rtm_schema_model_load import GRID
from rtm_schema_release import API, NAMES, append, deployment_fixture, envelope, event, forecast, new_port, responses, train
from rtm_schema_transports import http_endpoint, mcp_endpoint
from test_rtm_service import Client


VOLUME = "/var/lib/rtm"
DATABASE = VOLUME + "/durable.sqlite3"
OPTIONS = ("--host", "0.0.0.0", "--db", DATABASE, "--checkpoint", "/opt/model", "--token-file", VOLUME + "/viewer",
           "--executor-token-file", VOLUME + "/executor", "--schema-manifest", VOLUME + "/manifest",
           "--memory-weights", "/app/research/models/rtm-persistent-sparse.safetensors")
SEED = """
import json, os, sys
from pathlib import Path
target = Path('/var/lib/rtm')
data = json.load(sys.stdin)
os.chown(target, 10001, 10001)
os.chmod(target, 0o700)
for name in ('viewer', 'executor', 'manifest'):
    path = target / name
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'w') as file:
        file.write(data[name])
    os.chown(path, 10001, 10001)
"""
LOCK = """
import sqlite3, sys, time
with sqlite3.connect(sys.argv[1], isolation_level=None) as conn:
    conn.execute('BEGIN IMMEDIATE')
    print('locked', flush=True)
    time.sleep(6.5)
    conn.rollback()
"""
COPY_CHECKPOINT = """
import os, shutil
from pathlib import Path
names = (
    'config.json', 'model.safetensors-00001-of-00001.safetensors', 'model.safetensors.index.json',
    'tokenizer.json', 'tokenizer_config.json',
)
size = 0
for name in names:
    source, target = Path('/source') / name, Path('/staged') / name
    with source.open('rb') as original, target.open('xb') as output:
        shutil.copyfileobj(original, output, 1024 * 1024)
        output.flush()
        os.fsync(output.fileno())
    target.chmod(0o444)
    size += target.stat().st_size
print(size)
"""


def docker(*arguments, **kwargs):
    return run(("docker", *arguments), check=True, capture_output=True, text=True, timeout=90, **kwargs).stdout.strip()

def assert_calibration(name, source):
    logs = run(("docker", "logs", name), check=True, stdout=-1, stderr=STDOUT, text=True, timeout=15).stdout
    assert [line.split(": ")[-1] for line in logs.splitlines() if "Schema decoder calibration:" in line] == [source]


@contextmanager
def volume_for(image, manifest, viewer, executor):
    volume = docker("volume", "create", "rtm-soak-" + secrets.token_hex(5))
    try:
        data = json.dumps({"viewer": viewer, "executor": executor, "manifest": json.dumps(manifest)})
        docker("run", "--rm", "-i", "--user", "0:0", "--network", "none", "-v", f"{volume}:{VOLUME}",
               "--entrypoint", "python", image, "-c", SEED, input=data)
        yield volume
    finally:
        docker("volume", "rm", volume)


@contextmanager
def staged_model(image, checkpoint):
    volume = docker("volume", "create", "rtm-soak-model-" + secrets.token_hex(5))
    try:
        began = monotonic()
        size = int(docker("run", "--rm", "--network", "none", "--user", "0:0",
                          "--mount", f"type=bind,src={checkpoint.resolve()},dst=/source,readonly",
                          "--mount", f"type=volume,src={volume},dst=/staged", "--entrypoint", "python", image,
                          "-c", COPY_CHECKPOINT))
        yield volume, size, monotonic() - began
    finally:
        docker("volume", "rm", volume)


@contextmanager
def container(image, volume, checkpoint, viewer, executor, *, checkpoint_volume=None, ready_limit=90,
              extra_options=()):
    port, name = new_port(), "rtm-soak-" + secrets.token_hex(5)
    started = monotonic()
    mount = (f"type=bind,src={checkpoint.resolve()},dst=/opt/model,readonly" if checkpoint_volume is None
             else f"type=volume,src={checkpoint_volume},dst=/opt/model,readonly")
    docker("run", "-d", "--name", name, "--read-only", "--tmpfs", "/tmp", "--cap-drop", "ALL",
           "--security-opt", "no-new-privileges", "-p", f"127.0.0.1:{port}:8787",
           "--env", "HF_HOME=/tmp/hf", "--env", "XDG_CACHE_HOME=/tmp/rtm-cache",
           "--mount", mount,
           "-v", f"{volume}:{VOLUME}", image, "serve", *OPTIONS, *extra_options)
    try:
        client, writer = Client(port, viewer, timeout=10), Client(port, executor, timeout=10)
        deadline = started + ready_limit
        while monotonic() < deadline:
            try:
                if client.request("GET", "/readyz", auth=False) == (200, {"ready": True}):
                    break
            except (OSError, TimeoutError):
                pass
            sleep(0.1)
        else:
            raise RuntimeError(f"Container was not ready within {ready_limit}s.")
        startup = monotonic() - started
        configuration = json.loads(docker("inspect", name))[0]
        assert configuration["HostConfig"]["ReadonlyRootfs"] and "ALL" in configuration["HostConfig"]["CapDrop"]
        assert any(mount["Destination"] == "/opt/model" and not mount["RW"] for mount in configuration["Mounts"])
        assert docker("exec", name, "id", "-u") == "10001"
        yield name, client, writer, startup
    except BaseException:
        diagnostics = run(("docker", "logs", "--tail", "25", name), capture_output=True, text=True, timeout=15)
        print(diagnostics.stdout + diagnostics.stderr, file=sys.stderr, flush=True)
        raise
    finally:
        docker("rm", "-f", name)


def hold_lock(name, writer, scope, receipt):
    process = Popen(("docker", "exec", name, "python", "-c", LOCK, DATABASE), stdout=-1, text=True)
    try:
        assert process.stdout.readline().strip() == "locked"
        request = HTTPConnection("127.0.0.1", writer.port, timeout=12)
        try:
            request.request("POST", f"{API}/{scope}/events", json.dumps(receipt),
                            {"Authorization": f"Bearer {writer.token}", "Content-Type": "application/json"})
            response = request.getresponse()
            assert response.status == 503 and response.getheader("Retry-After") == "1"
            assert json.loads(response.read())["error"] == "busy"
        finally:
            request.close()
        assert process.wait(timeout=15) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        process.stdout.close()
    committed = append(writer, scope, receipt)
    assert append(writer, scope, receipt, expected=200) == {"revision": committed["revision"], "replayed": True}
    return committed["revision"]


def soak(client, writer, cases, trained, *, paced, duration):
    name = NAMES[0]
    schema, payload, execute = cases[name]
    last, queries, seed = trained[name]
    baseline = last["rejected"]
    start = monotonic()
    deadline = start + duration
    edit_count = 2 * ((duration - 6) // 8)

    def edits():
        revision = next(iter(seed.values()))["revision"]
        expected = {revision: seed}
        for step in range(edit_count):
            sleep(max(0, start + (step + 1) * 4 - monotonic()))
            checked = execute(payload(*GRID[last["point"]], "soak-confirmation"))
            assert checked == baseline
            outcome = checked if step % 2 else 1 - checked
            receipt = event(schema, f"soak-{step}", revision, "correct", target=last["event_id"], rejected=outcome)
            revision = append(writer, name, receipt)["revision"]
            expected[revision] = {i: forecast(client, name, schema, payload, i) for i in queries}
        return expected, revision, last

    def traffic(number):
        data, count = [], 0
        target = start + number / 48
        headers = {"Authorization": f"Bearer {client.token}", "Content-Type": "application/json"}
        with closing(HTTPConnection("127.0.0.1", client.port, timeout=10)) as connection:
            while monotonic() < deadline:
                if paced:
                    sleep(max(0, target - monotonic()))
                current = NAMES[(count + number) % 2]
                spec, make, _ = cases[current]
                choices = trained[current][1]
                query = choices[(count // 2 + number) % len(choices)]
                body = envelope(spec, make, query)
                moment = perf_counter()
                try:
                    if paced:
                        connection.request("POST", f"{API}/{current}/forecast", json.dumps(body), headers)
                        response = connection.getresponse()
                        status, raw = response.status, response.read()
                        result = json.loads(raw) if status == 200 else None
                    else:
                        status, result = client.request("POST", f"{API}/{current}/forecast", body)
                except (OSError, HTTPException):
                    connection.close()
                    status, result = 0, None
                data.append((current, query, status, result, (perf_counter() - moment) * 1000))
                count += 1
                if paced:
                    elapsed = monotonic() - start
                    rate = 10 if elapsed >= 15 and elapsed % 15 < 3 else 6
                    target = max(target + 1 / rate, monotonic())
        return data

    with ThreadPoolExecutor(9) as pool:
        writer_future = pool.submit(edits)
        readers = [pool.submit(traffic, i) for i in range(8)]
        indexed, last_revision, receipt = writer_future.result(timeout=duration + 30)
        records = [record for future in readers for record in future.result(timeout=duration + 30)]
    wall = monotonic() - start
    successful = [row for row in records if row[2] == 200]
    assert successful, "The load driver received no successful response."
    for current, query, _, result, _ in successful:
        expected = indexed[result["revision"]][query] if current == name else trained[current][2][query]
        assert result == expected
    latency = sorted(row[4] for row in successful)
    return {"requests": len(records), "successful": len(successful), "elapsedSeconds": wall,
            "errorRate": 1 - len(successful) / len(records), "p50Ms": median(latency),
            "p95Ms": latency[ceil(0.95 * len(latency)) - 1], "p99Ms": latency[ceil(0.99 * len(latency)) - 1],
            "connectionErrors": sum(row[2] == 0 for row in records),
            "requestsPerSecond": len(records) / wall, "revisionMismatches": 0,
            "observedRevisions": len({(row[0], row[3]["revision"]) for row in successful})}, last_revision, receipt


def resident_kib(container_name):
    return next(int(line.split()[1]) for line in docker("exec", container_name, "cat", "/proc/1/status").splitlines()
                if line.startswith("VmRSS:"))


def exercise(image, checkpoint, *, paced, duration, checkpoint_volume=None, durable_cache=False):
    with http_endpoint() as http, mcp_endpoint() as mcp:
        cases, configuration = deployment_fixture(http, mcp)
        viewer, executor = secrets.token_hex(32), secrets.token_hex(32)
        with volume_for(image, configuration, viewer, executor) as volume:
            with container(image, volume, checkpoint, viewer, executor, checkpoint_volume=checkpoint_volume,
                           ready_limit=120 if durable_cache else 90) as (instance, read, write, startup):
                if durable_cache:
                    assert_calibration(instance, "computed")
                trained = {name: train(read, write, name, *parameters) for name, parameters in cases.items()}
                initial_rss = resident_kib(instance)
                traffic, revision, latest = soak(read, write, cases, trained, paced=paced, duration=duration)
                final_rss = resident_kib(instance)
                residence = {"before": initial_rss, "after": final_rss, "growth": final_rss - initial_rss}
                print(json.dumps({"phase": "traffic_complete", "startupSeconds": startup, "traffic": traffic,
                                  "residentKiB": residence}), file=sys.stderr, flush=True)
                receipt = event(cases[NAMES[0]][0], "lock-retry", revision, "correct",
                                target=latest["event_id"], rejected=latest["rejected"])
                accepted = hold_lock(instance, write, NAMES[0], receipt)
                saved = responses(read, cases, trained)
                assert saved[NAMES[0]][trained[NAMES[0]][1][0]]["revision"] == accepted
                assert read.request("GET", "/metrics")[0] == 200
                docker("kill", "--signal", "KILL", instance)
                assert docker("inspect", instance, "--format", "{{.State.ExitCode}}") == "137"
            with container(image, volume, checkpoint, viewer, executor, checkpoint_volume=checkpoint_volume) as (instance, read, write, recovery):
                if durable_cache:
                    assert_calibration(instance, "restored")
                assert responses(read, cases, trained) == saved
                assert append(write, NAMES[0], receipt, expected=200) == {"revision": accepted, "replayed": True}
    metadata = json.loads(docker("image", "inspect", image))[0]
    assert (metadata["Os"], metadata["Architecture"]) == ("linux", "arm64")
    return {"containerImage": metadata["Id"], "startupSeconds": startup, "recoverySeconds": recovery,
            "nonRootUser": 10001, "readOnlyRoot": True, "traffic": traffic, "lockRetryExact": True,
            "killRecoveryExact": True, "lastAcknowledged": accepted,
            "residentKiB": residence}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--paced", action="store_true")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--single-warmup", action="store_true")
    parser.add_argument("--durable-cache", action="store_true")
    parser.add_argument("--ten-minute", action="store_true")
    args = parser.parse_args()
    if args.extended and not args.paced:
        parser.error("--extended requires --paced")
    if args.staged and not args.extended:
        parser.error("--staged requires --extended")
    if args.single_warmup and not args.staged:
        parser.error("--single-warmup requires --staged")
    if args.durable_cache and (not args.staged or args.single_warmup):
        parser.error("--durable-cache requires --staged and cannot be combined with --single-warmup")
    if args.ten_minute and not args.durable_cache:
        parser.error("--ten-minute requires --durable-cache")
    signal.alarm(960 if args.ten_minute else 600 if args.durable_cache else 540 if args.extended else 420)
    started = monotonic()
    duration = 600 if args.ten_minute else 300 if args.extended else 65
    if args.staged:
        with staged_model(args.image, args.checkpoint) as (volume, size, staging):
            validation = exercise(args.image, args.checkpoint, paced=args.paced, duration=duration, checkpoint_volume=volume,
                                  durable_cache=args.durable_cache)
            validation.update(checkpointBytes=size, stagingSeconds=staging)
            if args.durable_cache:
                validation.update(initialCalibration="computed", restartCalibration="restored")
    else:
        validation = exercise(args.image, args.checkpoint, paced=args.paced, duration=duration)
    traffic = validation["traffic"]
    minimum_requests, minimum_time = ((25000, 600) if args.ten_minute else (10000, 300) if args.extended else (2000, 60))
    passed = (traffic["requests"] >= minimum_requests and traffic["elapsedSeconds"] >= minimum_time and traffic["errorRate"] <= 0.005
              and traffic["p95Ms"] <= 200 and traffic["p99Ms"] <= 500 and validation["recoverySeconds"] <= 90)
    if args.extended:
        passed = passed and validation["residentKiB"]["growth"] <= 128 * 1024
    run_id = (253 if args.ten_minute else 236 if args.durable_cache else 234 if args.single_warmup else 232 if args.staged else
              230 if args.extended else 229 if args.paced else 227)
    print(json.dumps({"run": run_id, "seconds": monotonic() - started,
                      "trafficSource": "controlled loopback traffic to Linux ARM64",
                      "decision": "keep" if passed else "discard", **validation}, indent=2))


if __name__ == "__main__":
    main()
