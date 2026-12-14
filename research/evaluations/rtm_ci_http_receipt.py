"""Replay a committed public forecast through the ordinary deployed HTTP command."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from http.client import HTTPConnection
import json
from math import ceil
from pathlib import Path
import secrets
from socket import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep


ROUTE = "/v1/operations/forecast"
CALLS = 24


def request(port, path, body=None, token=None):
    method = "GET" if body is None else "POST"
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    connection = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path, None if body is None else json.dumps(body), headers)
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


@contextmanager
def serve(root, checkpoint):
    with socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    command = (sys.executable, "-m", "rtm_service", "serve", "--checkpoint", checkpoint,
               "--db", root / "verification.sqlite3", "--token-file", root / "token", "--port", str(port))
    started = monotonic()
    log = root / "uvicorn.log"
    with log.open("w") as output:
        process = subprocess.Popen(command, stdout=output, stderr=output)
        try:
            while monotonic()-started < 180 and process.poll() is None:
                try:
                    if request(port, "/readyz") == (200, {"ready": True}):
                        break
                except (OSError, ValueError):
                    pass
                sleep(0.1)
            else:
                raise RuntimeError(log.read_text()[-5000:])
            yield process, port, monotonic()-started
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)


def run(input_path, prediction_path, checkpoint):
    raw = input_path.read_bytes()
    observed, expected = json.loads(raw), json.loads(prediction_path.read_bytes())
    assert expected["inputSha256"] == sha256(raw).hexdigest()
    body = observed["forecast"]
    nominal = {"status": "predicted", "total_seconds": expected["rtm"], "as_of": body["as_of"],
               "supported_phases": expected["supportedPhases"]}
    with TemporaryDirectory(prefix="rtm-ci-http-receipt-") as temporary:
        root = Path(temporary)
        token = secrets.token_hex(24)
        path = root / "token"
        path.write_text(token)
        path.chmod(0o600)
        elapsed = []
        with serve(root, checkpoint) as (process, port, first_boot):
            assert request(port, ROUTE, body)[0] == 401
            assert request(port, ROUTE, {**body, "status": "completed"}, token)[1]["status"] == "abstained"
            assert request(port, ROUTE, {**body, "probe_seconds": body["elapsed_seconds"]+1}, token)[0] == 422
            for _ in range(CALLS):
                start = monotonic()
                assert request(port, ROUTE, body, token) == (200, nominal)
                elapsed.append(1_000*(monotonic()-start))
            process.kill()
            assert process.wait(timeout=20) < 0
        with serve(root, checkpoint) as (_, port, second_boot):
            assert request(port, ROUTE, body, token) == (200, nominal)
    p95 = sorted(elapsed)[ceil(.95*len(elapsed))-1]
    return {"run": 422, "accepted": p95 <= 500, "inputSha256": expected["inputSha256"],
            "matchedHttpForecasts": CALLS, "matchedAfterRestart": True, "warmP95Milliseconds": p95,
            "serviceReadySeconds": [first_boot, second_boot], "controls": {"missingToken": 401, "completed": "abstained",
                                                                           "invalidDuration": 422},
            "localReplayAfterOutcome": True, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.prediction, args.checkpoint), indent=2))
