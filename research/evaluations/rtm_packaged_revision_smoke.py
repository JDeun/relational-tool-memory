"""Replay two independently signed scopes against the untouched release image."""

import argparse
import gzip
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


def request(port, route, token=None, body=None):
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}{route}", data=data, headers=headers), timeout=15) as response:
        return response.status, json.load(response)


@contextmanager
def service(options, root, database):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    command = [sys.executable, "-m", "rtm_service", "serve", *options, "--db", str(database), "--port", str(port),
               "--token-file", str(root / "viewer"), "--executor-token-file", str(root / "executor")]
    with (root / "server.log").open("a") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    if request(port, "/readyz") == (200, {"ready": True}):
                        break
                except (URLError, OSError):
                    time.sleep(.2)
            else:
                raise RuntimeError((root / "server.log").read_text()[-6000:])
            yield process, port
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=30)


def verify_forecasts(port, executor, records):
    maximum = 0
    for record in records:
        route = f"/v2/schema-memories/{record['meta']['name']}/revision-memory-comparison"
        for row in record["rows"][:4]:
            status, response = request(port, route, executor, row["query"])
            expected = row["response"]
            assert status == 200 and response["status"] == "predicted", (status, response)
            assert response.keys() == expected.keys()
            assert all(response[key] == expected[key] for key in expected if key != "probabilities")
            assert response["probabilities"].keys() == expected["probabilities"].keys()
            for key, actual in response["probabilities"].items():
                delta = abs(actual - expected["probabilities"][key])
                assert delta <= (.002 if key == "learned" else 1e-10), (key, delta)
                maximum = max(maximum, delta)
    return maximum


def seed_scope(port, executor, entry):
    meta = entry["meta"]
    route = f"/v2/schema-memories/{meta['name']}"
    _, plan = request(port, route + "/revision-evidence-plan", executor)
    assert plan["plan_sha256"] == meta["plan"]
    for i, version in enumerate(("r669-parser-before", "r669-parser-after")):
        change = {"event_id": f"epoch-{i}", "expected_revision": i, "type": "policy_epoch",
                  "policy_version": version, "source": meta["source"],
                  "schema_sha256": entry["rows"][0]["query"]["forecast"]["schema_sha256"]}
        assert request(port, route + "/events", executor, change) == (201, {"revision": i + 1, "replayed": False})
    for event in entry["events"]:
        assert request(port, route + "/events", executor, event) == (
            201, {"revision": event["expected_revision"] + 1, "replayed": False})


def verify(checkpoint, evidence, release):
    assert os.getuid() == 10001
    with gzip.open(evidence, "rt") as file:
        tape = json.load(file)
    records = tape["sealed"]["scopes"][:2]
    assert {entry["meta"]["source"] for entry in records} == {"openapi", "mcp"}
    with tempfile.TemporaryDirectory(prefix="rtm-packaged-prefix-") as directory:
        root = Path(directory)
        manifest = root / "scopes.json"
        scopes = [{k: v for k, v in entry["meta"].items() if k not in ("source", "plan")} for entry in records]
        manifest.write_text(json.dumps({"scopes": scopes}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        model = ["--schema-manifest", str(manifest), "--checkpoint", str(checkpoint),
                 "--memory-weights", "research/models/rtm-persistent-sparse.safetensors",
                 "--revision-memory-weights", "research/models/rtm-paired-revision.safetensors"]
        options = model + [item for entry in records for item in ("--versioned-execution-scope", entry["meta"]["name"])]
        database, backup = root / "evidence.sqlite", root / "backup.sqlite"
        with service(options, root, database) as (process, port):
            for entry in records:
                seed_scope(port, executor, entry)
            maximum = verify_forecasts(port, executor, records)
            process.kill()
            assert process.wait(timeout=15) == -9
        subprocess.run([sys.executable, "-m", "rtm_service", "backup", "--db", str(database),
                        "--output", str(backup)], check=True)
        with service(options, root, backup) as (_process, port):
            maximum = max(maximum, verify_forecasts(port, executor, records))
        audited = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema",
                                                      "--db", str(backup), *model]))
        assert audited == {entry["meta"]["name"]: 10 for entry in records}
    return {"release": release, "uid": os.getuid(), "forecasts": 8, "restoredForecasts": 8,
            "maxProbabilityDifference": maximum, "audit": audited, "forecastSeal": tape["seal"],
            "python": sys.version.split()[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--release", required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.checkpoint, args.evidence, args.release), sort_keys=True))
