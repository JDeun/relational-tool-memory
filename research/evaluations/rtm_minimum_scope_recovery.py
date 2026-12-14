"""Verify the cold-start revision check with the real cross-host backups."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import monotonic

from rtm_cross_host_schema_recovery import FILES, audit, compare, create_tokens, digest, options, snapshot
from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import append, event, serve
from rtm_service.ledger import Ledger


def refused(directory, command, database, tokens, expected):
    (directory / "server.log").unlink(missing_ok=True)
    try:
        with serve(directory, command, database, *tokens):
            raise AssertionError("An invalid restore opened the API listener.")
    except RuntimeError as exc:
        assert expected in str(exc), str(exc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    witness = json.loads((args.evidence / "witness.json").read_bytes())
    assert witness["digests"] == {name: digest(args.evidence / name) for name in FILES}
    assert witness["weights"] == digest(args.weights)
    latest = witness["revisions"]["latest"]
    with TemporaryDirectory(prefix="rtm-scope-minimum-") as temp:
        directory = args.directory = Path(temp)
        for name in FILES:
            copyfile(args.evidence / name, directory / name)
        manifest = json.loads((directory / "manifest.json").read_bytes())
        schemas = {entry["name"]: ToolSchema(entry["schema"]) for entry in manifest["scopes"]}
        old, active = (directory / filename for filename in FILES[1:])
        minimum, corrupted, absent = (directory / name for name in ("minimum.json", "invalid.sqlite3", "absent.sqlite3"))
        tokens = create_tokens(directory)
        cli = (*options(args), "--minimum-scope-revisions", minimum)
        minimum.write_text(json.dumps(latest))
        refused(directory, cli, old, tokens, "below the configured minimum for openapi")
        refused(directory, cli, absent, tokens, "requires an existing ledger")
        assert not absent.exists()
        minimum.write_text(json.dumps({"openapi": latest["openapi"]}))
        refused(directory, cli, active, tokens, "for each declared scope")
        minimum.write_text(json.dumps(latest))
        copyfile(active, corrupted)
        with Ledger(corrupted).connect(write=True) as db:
            db.execute("UPDATE events SET digest='test-corrupt' WHERE name='openapi' AND revision=?", (latest["openapi"],))
        refused(directory, cli, corrupted, tokens, "ledger audit failed")
        queries = witness["queries"]
        with serve(directory, cli, active, *tokens) as (_, reader, writer):
            difference = compare(witness["after"], snapshot(reader, schemas, queries))
            change = event(schemas["openapi"], "recovery-minimum-retraction", latest["openapi"], "retract",
                           target="site-recovery-contradiction")
            revision = append(writer, "openapi", change)["revision"]
            after = {**witness["before"], "openapi": [{**row, "revision": revision} for row in witness["before"]["openapi"]]}
            difference = max(difference, compare(after, snapshot(reader, schemas, queries)))
        with serve(directory, cli, active, *tokens) as (_, reader, _):
            difference = max(difference, compare(after, snapshot(reader, schemas, queries)))
        audited = audit(active, args)
        assert audited == {**latest, "openapi": revision}
    passed = difference <= .00001 and sum(map(len, queries.values())) == 24
    print(json.dumps({"run": 306, "decision": "keep" if passed else "discard", "minimums": latest,
                      "refused": ["older-backup", "missing-ledger", "missing-scope", "corrupted-event"],
                      "initial_matching_forecasts": sum(map(len, queries.values())), "restart_audited": audited,
                      "maximum_probability_difference": difference, "seconds": monotonic()-started,
                      "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    main()
