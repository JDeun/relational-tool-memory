"""Create cold-recovery evidence on Linux and audit the restore on macOS."""

import argparse
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path
import secrets
import sqlite3
import subprocess
import sys
from time import monotonic

from rtm_bounded_forecast_product import declaration, request, train
from rtm_schema_release import API, append, event, serve
from rtm_schema_transports import http_endpoint, http_payload, mcp_endpoint, mcp_payload
from rtm_model.tool_schema import ToolSchema


FILES = ("manifest.json", "older.sqlite3", "newest.sqlite3")
PAYLOADS = {"openapi": http_payload, "mcp": mcp_payload}


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def options(args):
    return ("--checkpoint", args.checkpoint, "--schema-manifest", args.directory / "manifest.json",
            "--memory-weights", args.weights)


def backup(database, destination):
    subprocess.run((sys.executable, "-m", "rtm_service", "backup", "--db", database, "--output", destination),
                   check=True, timeout=25)


def audit(database, args):
    command = (sys.executable, "-m", "rtm_service", "audit-schema", "--db", database, *options(args))
    return json.loads(subprocess.check_output(command, timeout=95))


def create_tokens(directory):
    credentials = tuple(secrets.token_hex(24) for _ in range(2))
    for filename, token in zip(("viewer", "executor"), credentials, strict=True):
        path = directory / filename
        with path.open("x") as writer:
            writer.write(token)
        path.chmod(0o600)
    return credentials


def snapshot(reader, schemas, queries):
    return {name: [request(reader, name, schema, PAYLOADS[name], point)[0] for point in queries[name]]
            for name, schema in schemas.items()}


def train_scopes(reader, writer, registered, schemas, queries, invoke):
    revisions, firsts = {}, {}
    for name, (definition, grid, _) in registered.items():
        revisions[name], firsts[name], _ = train(reader, writer, name, schemas[name], definition["points"], grid,
                                                invoke[name])
    before = snapshot(reader, schemas, queries)
    for name, rows in before.items():
        outcomes = [invoke[name](PAYLOADS[name](*point, "recovery-holdout")) for point in queries[name]]
        assert all(row["status"] == "predicted" and int(row["probability"] >= .5) == outcome
                   for row, outcome in zip(rows, outcomes, strict=True))
    return before, revisions, firsts["openapi"]


def primary(args):
    directory = args.directory
    directory.mkdir(mode=0o700)
    database = directory / "live.sqlite3"
    with http_endpoint() as http, mcp_endpoint() as mcp:
        schemas, invoke = {"openapi": http[0], "mcp": mcp[0]}, {"openapi": http[1], "mcp": mcp[1]}
        registered = {name: declaration(name, schema, PAYLOADS[name]) for name, schema in schemas.items()}
        queries = {name: parts[2] for name, parts in registered.items()}
        manifest = {"scopes": [parts[0] for parts in registered.values()]}
        (directory / "manifest.json").write_text(json.dumps(manifest))
        viewer, executor = create_tokens(directory)
        with serve(directory, options(args), database, viewer, executor) as (process, reader, writer):
            before, revisions, point = train_scopes(reader, writer, registered, schemas, queries, invoke)
            backup(database, directory / "older.sqlite3")
            index, outcome = point
            schema = schemas["openapi"]
            update = event(schema, "site-recovery-contradiction", revisions["openapi"], "observe",
                           point=index, rejected=1-outcome)
            latest = {**revisions, "openapi": append(writer, "openapi", update)["revision"]}
            after = snapshot(reader, schemas, queries)
            assert all(row == {"status": "abstained", "revision": latest["openapi"]} for row in after["openapi"])
            assert before["mcp"] == after["mcp"]
            backup(database, directory / "newest.sqlite3")
            process.kill()
            assert process.wait(timeout=20) != 0
    assert audit(directory / "newest.sqlite3", args) == latest
    witness = {"run": 304, "digests": {name: digest(directory / name) for name in FILES},
               "weights": digest(args.weights), "revisions": {"old": revisions, "latest": latest},
               "queries": queries, "before": before, "after": after, "source_killed": True}
    (directory / "witness.json").write_text(json.dumps(witness, indent=2)+"\n")
    print(json.dumps({"revisions": witness["revisions"], "digests": witness["digests"], "source_killed": True}))


def compare(expected, actual):
    difference = 0
    for name, rows in expected.items():
        for old, new in zip(rows, actual[name], strict=True):
            assert old["status"] == new["status"] and old["revision"] == new["revision"]
            if old["status"] == "predicted":
                assert (old["probability"] >= .5) == (new["probability"] >= .5)
                difference = max(difference, abs(old["probability"]-new["probability"]))
    return difference


def restore(args):
    started = monotonic()
    directory = args.directory
    witness = json.loads((directory / "witness.json").read_bytes())
    assert witness["source_killed"] is True
    assert {name: digest(directory / name) for name in FILES} == witness["digests"]
    assert digest(args.weights) == witness["weights"]
    manifest = json.loads((directory / "manifest.json").read_bytes())
    schemas = {entry["name"]: ToolSchema(entry["schema"]) for entry in manifest["scopes"]}
    older, newest = (directory / filename for filename in FILES[1:])
    old, latest = (witness["revisions"][key] for key in ("old", "latest"))
    assert old != latest and audit(older, args) == old and audit(newest, args) == latest
    database = directory / "restored.sqlite3"
    backup(newest, database)
    viewer, executor = create_tokens(directory)
    queries = witness["queries"]
    with serve(directory, options(args), database, viewer, executor) as (_, reader, writer):
        migrated = snapshot(reader, schemas, queries)
        cold = monotonic()-started
        difference = compare(witness["after"], migrated)
        route = f"{API}/openapi/events"
        schema = schemas["openapi"]
        target = "site-recovery-contradiction"
        stale = event(schema, "stale-recovery-write", old["openapi"], "retract", target=target)
        assert writer.request("POST", route, stale)[0] == 409
        assert reader.request("POST", route, stale)[0] == 401
        retract = event(schema, "standby-confirmed-retraction", latest["openapi"], "retract", target=target)
        revision = append(writer, "openapi", retract)["revision"]
        expected = {**witness["before"], "openapi": [{**row, "revision": revision} for row in witness["before"]["openapi"]]}
        current = snapshot(reader, schemas, queries)
        difference = max(difference, compare(expected, current))
    audited = audit(database, args)
    assert audited == {**latest, "openapi": revision}
    with closing(sqlite3.connect(newest)) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    passed = cold <= 120 and difference <= .00001 and sum(map(len, queries.values())) == 24
    print(json.dumps({"run": 304, "decision": "keep" if passed else "discard", "restore_seconds": cold,
                      "maximum_probability_difference": difference, "forecast_cases": sum(map(len, queries.values())),
                      "audits": {"older": old, "newest": latest, "restored": audited}, "transfer_sha256": witness["digests"],
                      "fresh_credentials": True, "rejected_stale_revision": True, "source_killed": True,
                      "approved_customer_cases": 0}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("primary", "restore"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    (primary if args.stage == "primary" else restore)(args)


if __name__ == "__main__":
    main()
