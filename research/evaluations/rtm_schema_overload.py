import argparse
from contextlib import ExitStack, closing
from http.client import HTTPConnection
import json
from pathlib import Path
import secrets
import signal
from tempfile import TemporaryDirectory
from time import monotonic

from rtm_schema_model_load import GRID
from rtm_schema_release import API, NAMES, append, deployment_fixture, envelope, event, responses, serve, train
from rtm_schema_transports import http_endpoint, mcp_endpoint


def authenticated(connection, client, path, payload):
    connection.request("POST", path, json.dumps(payload),
                       {"Authorization": f"Bearer {client.token}", "Content-Type": "application/json"})
    response = connection.getresponse()
    return response.status, response.read()


def exercise(read, write, cases, trained):
    scope = NAMES[0]
    schema, make, execute = cases[scope]
    receipt, queries, _ = trained[scope]
    point = receipt["point"]
    forecast_path, event_path = f"{API}/{scope}/forecast", f"{API}/{scope}/events"
    query = envelope(schema, make, queries[0])
    results = []
    for attempt in range(3):
        before = responses(read, cases, trained)
        previous = before[scope][queries[0]]
        revision = previous["revision"]
        identity = f"retry-overload-{attempt}"
        actual = execute(make(*GRID[point], identity))
        assert actual == receipt["rejected"]
        change = event(schema, identity, revision, "observe", point=point, rejected=actual)
        with ExitStack() as clients:
            for _ in range(63):
                connection = clients.enter_context(closing(HTTPConnection("127.0.0.1", read.port, timeout=5)))
                status, body = authenticated(connection, read, forecast_path, query)
                assert status == 200 and json.loads(body) == previous
            with closing(HTTPConnection("127.0.0.1", write.port, timeout=5)) as excess:
                status, _ = authenticated(excess, write, event_path, change)
                assert status == 503
            released = monotonic()
        assert responses(read, cases, trained) == before
        recovered = monotonic() - released
        assert recovered <= 5
        committed = {"revision": revision + 1, "replayed": False}
        assert append(write, scope, change) == committed
        assert append(write, scope, change, expected=200) == {**committed, "replayed": True}
        results.append({"authorizedForecastConnections": 63, "overloadWriteStatus": status,
                        "recoverySeconds": recovered, "replayedRevision": revision + 1})
    return results


def evaluate(checkpoint, weights):
    with TemporaryDirectory(prefix="rtm-overload-") as tmp, http_endpoint() as http, mcp_endpoint() as mcp:
        directory = Path(tmp)
        cases, configuration = deployment_fixture(http, mcp)
        manifest = directory / "manifest"
        manifest.write_text(json.dumps(configuration))
        viewer, executor = secrets.token_hex(32), secrets.token_hex(32)
        for label, token in (("viewer", viewer), ("executor", executor)):
            token_path = directory / label
            token_path.touch(mode=0o600)
            token_path.write_text(token)
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        with serve(directory, common, directory / "state.sqlite3", viewer, executor) as (_process, read, write):
            trained = {name: train(read, write, name, *setup) for name, setup in cases.items()}
            return exercise(read, write, cases, trained)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(180)
    started = monotonic()
    trials = evaluate(args.checkpoint, args.weights)
    print(json.dumps({"run": 239, "decision": "keep", "seconds": monotonic() - started, "trials": trials,
                      "uncommittedOnOverload": True, "exactRetryAfterRecovery": True}, indent=2))


if __name__ == "__main__":
    main()
