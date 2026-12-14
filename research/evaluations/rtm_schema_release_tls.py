import argparse
from contextlib import closing
from functools import partial
from http.client import HTTPSConnection
import json
from pathlib import Path
import secrets
import signal
import ssl
import sqlite3
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from rtm_service.api import MAX_BODY
from rtm_schema_model_load import GRID
from rtm_schema_release import API, append, envelope, event, new_port, serve
from rtm_schema_transports import http_endpoint, http_payload


class HTTPSClient:
    def __init__(self, port, token, timeout=15, *, context):
        self.port, self.token, self.timeout, self.context = port, token, timeout, context

    def request(self, method, path, payload=None, *, raw=None, auth=True):
        data = raw if raw is not None else json.dumps(payload).encode() if payload is not None else None
        headers = {"Authorization": f"Bearer {self.token}"} if auth else {}
        if data is not None:
            headers["Content-Type"] = "application/json"
        with closing(HTTPSConnection("127.0.0.1", self.port, timeout=self.timeout, context=self.context)) as connection:
            connection.request(method, path, data, headers)
            response = connection.getresponse()
            return response.status, json.loads(response.read())

    def protocol(self):
        with closing(HTTPSConnection("127.0.0.1", self.port, timeout=self.timeout, context=self.context)) as connection:
            connection.connect()
            return connection.sock.version()


def certificate(directory):
    config, cert, key = directory / "tls.cnf", directory / "tls.crt", directory / "tls.key"
    config.write_text("""[req]
distinguished_name=rdn
x509_extensions=identity
prompt=no
[rdn]
CN=127.0.0.1
[identity]
subjectAltName=IP:127.0.0.1
""")
    run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(cert),
         "-days", "1", "-config", str(config)], check=True, capture_output=True, timeout=20)
    return cert, key


def verify(checkpoint, weights, *, challenge_calibration=False):
    with TemporaryDirectory(prefix="rtm-schema-tls-") as tmp, http_endpoint() as (schema, execute, _):
        directory = Path(tmp)
        cert, key = certificate(directory)
        factory = partial(HTTPSClient, context=ssl.create_default_context(cafile=str(cert)))
        viewer, executor = secrets.token_hex(32), secrets.token_hex(32)
        for name, token in (("viewer", viewer), ("executor", executor)):
            token_file = directory / name
            token_file.touch(mode=0o600)
            token_file.write_text(token)
        manifest = directory / "manifest.json"
        scope = {"name": "tls-preview", "schema": schema.document, "compound": False,
                 "points": [{"payload": http_payload(*point, "trusted-context"), "context": {}} for point in GRID]}
        manifest.write_text(json.dumps({"scopes": [scope]}))
        database = directory / "state.sqlite3"
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest),
                  "--ssl-certfile", str(cert), "--ssl-keyfile", str(key))
        prefix = API + "/tls-preview"
        payload = envelope(schema, http_payload, 0)
        truth = execute(payload["payload"])
        receipt = event(schema, "confirmed-over-tls", 0, "observe", point=0, rejected=truth)
        with serve(directory, common, database, viewer, executor, client_factory=factory) as (_process, read, write):
            negotiated = read.protocol()
            assert negotiated in ("TLSv1.2", "TLSv1.3")
            try:
                HTTPSClient(read.port, viewer, context=ssl.create_default_context()).request("GET", "/readyz")
            except ssl.SSLCertVerificationError:
                pass
            else:
                raise AssertionError("A client without the expected certificate trust accepted the TLS connection.")
            no_auth = read.request("POST", prefix + "/forecast", payload, auth=False)[0]
            read_token_write = read.request("POST", prefix + "/events", receipt)[0]
            oversized = read.request("POST", prefix + "/forecast", raw=b'"' + b'a' * MAX_BODY + b'"')[0]
            assert (no_auth, read_token_write, oversized) == (401, 401, 413)
            assert append(write, "tls-preview", receipt)["revision"] == 1
            status, original = read.request("POST", prefix + "/forecast", payload)
            assert status == 200 and original["revision"] == 1 and int(original["probability"] >= 0.5) == truth

        started = monotonic()
        updated = {**scope, "schema": {**scope["schema"], "minProperties": 1}}
        assert updated["schema"] != scope["schema"]
        manifest.write_text(json.dumps({"scopes": [updated]}))
        command = (sys.executable, "-m", "rtm_service", "serve", *common, "--db", str(database), "--port", str(new_port()),
                   "--token-file", str(directory / "viewer"), "--executor-token-file", str(directory / "executor"))
        refused = run(command, capture_output=True, text=True, timeout=45)
        assert refused.returncode != 0 and "different initial schema" in refused.stderr
        manifest.write_text(json.dumps({"scopes": [scope]}))
        with serve(directory, common, database, viewer, executor, client_factory=factory) as (_process, read, write):
            assert read.request("POST", prefix + "/forecast", payload) == (200, original)
            assert append(write, "tls-preview", receipt, expected=200) == {"revision": 1, "replayed": True}
        rollback = monotonic() - started
        measured = {"tlsProtocol": negotiated, "certificateVerified": True, "untrustedCertificateRejected": True,
                    "noAuthHttpStatus": no_auth, "readTokenWriteHttpStatus": read_token_write, "oversizedHttpStatus": oversized,
                    "incompatibleDeclarationRejected": True, "originalRevisionAndForecastRestored": True, "rollbackSeconds": rollback}
        if challenge_calibration:
            with closing(sqlite3.connect(database)) as db, db:
                (cached,) = db.execute("SELECT cache_key, payload, digest FROM schema_calibrations").fetchall()
                db.execute("UPDATE schema_calibrations SET payload='[0.49,0.51]'")
            started = monotonic()
            with serve(directory, common, database, viewer, executor, client_factory=factory) as (_process, read, write):
                assert read.request("POST", prefix + "/forecast", payload) == (200, original)
                assert append(write, "tls-preview", receipt, expected=200) == {"revision": 1, "replayed": True}
            with closing(sqlite3.connect(database)) as db:
                assert db.execute("SELECT cache_key, payload, digest FROM schema_calibrations").fetchall() == [cached]
            sources = [line.split(": ")[-1] for line in (directory / "server.log").read_text().splitlines()
                       if "Schema decoder calibration:" in line]
            assert sources == ["computed", "restored", "computed"]
            measured.update(calibrationSources=sources, calibrationRebuiltExactly=True,
                            damagedCacheRecoverySeconds=monotonic() - started)
    return measured


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--challenge-calibration", action="store_true")
    args = parser.parse_args()
    signal.alarm(300)
    began = monotonic()
    measured = verify(args.checkpoint, args.weights, challenge_calibration=args.challenge_calibration)
    passed = (not args.challenge_calibration
              or max(measured["rollbackSeconds"], measured["damagedCacheRecoverySeconds"]) <= 90)
    print(json.dumps({"run": 237 if args.challenge_calibration else 228, "seconds": monotonic() - began,
                      "decision": "keep" if passed else "discard", **measured}, indent=2))


if __name__ == "__main__":
    main()
