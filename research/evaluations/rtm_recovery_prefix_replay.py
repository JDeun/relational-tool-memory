"""Exercise valid and divergent continuations of GB10's physical recovery backups."""

import argparse
from contextlib import closing
import gc
from hashlib import file_digest
import json
from pathlib import Path
import secrets
from shutil import copyfile
from socket import socket
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

from rtm_model.schema_manifest import load_cases
from rtm_service.__main__ import open_schema_journal


SCOPE = "openapi"


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def receipt(path, scope, revision):
    with closing(sqlite3.connect(path)) as connection:
        stored, payload = connection.execute("SELECT digest,payload FROM events WHERE name=? AND revision=?",
                                             (scope, revision)).fetchone()
    return stored, json.loads(payload)


def read_query(journal, cases, witness):
    size, limit, cache = witness["queries"][SCOPE][0]
    payload = {"batch": {"segments": ["recovery-held"]*size, "schedule": {"limit": limit}}, "cache": cache}
    return journal.forecast(SCOPE, cases[SCOPE][0].measure(payload, context={}))


def legacy_paths(root, source, cases, witness):
    accepted = root / "accepted.sqlite3"
    divergent = root / "divergent.sqlite3"
    copyfile(source / "newest.sqlite3", accepted)
    copyfile(source / "older.sqlite3", divergent)
    first = open_schema_journal(accepted, cases, None)
    second = open_schema_journal(divergent, cases, None)
    checkpoint = witness["revisions"]["latest"][SCOPE]
    old_digest, original = receipt(accepted, SCOPE, checkpoint)
    alternate = {**original, "event_id": "valid-divergent-observation", "rejected": 1-original["rejected"]}
    assert second.append(SCOPE, alternate)[0] == checkpoint
    shared = {**alternate, "event_id": "shared-final-observation", "expected_revision": checkpoint}
    assert first.append(SCOPE, shared)[0] == second.append(SCOPE, shared)[0] == checkpoint+1
    last = receipt(accepted, SCOPE, checkpoint+1)[0]
    assert old_digest != receipt(divergent, SCOPE, checkpoint)[0]
    assert last == receipt(divergent, SCOPE, checkpoint+1)[0]
    minimum = root / "legacy.json"
    revisions = {**witness["revisions"]["latest"], SCOPE: checkpoint+1}
    minimum.write_text(json.dumps(revisions))
    original = open_schema_journal(accepted, cases, minimum)
    fork = open_schema_journal(divergent, cases, minimum)
    assert original.audit() == fork.audit() == revisions
    first_result = read_query(original, cases, witness)
    second_result = read_query(fork, cases, witness)
    assert first_result[0] == second_result[0] == revisions[SCOPE]
    assert first_result[1] is None and second_result[1] is not None
    return accepted, divergent, shared, {
        "validAudits": revisions, "sameFinalEventSha256": last, "legacyAdmittedBoth": True,
        "originalForecast": first_result[1], "divergentForecast": second_result[1],
    }


def forbid_listener(root, base, divergent, checkpoint):
    viewer, executor = root / "viewer", root / "executor"
    for path in (viewer, executor):
        path.write_text(secrets.token_hex(24))
        path.chmod(0o600)
    with socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = str(listener.getsockname()[1])
    result = subprocess.run((sys.executable, "-m", "rtm_service", "serve", "--db", divergent, *base,
                             "--token-file", viewer, "--executor-token-file", executor, "--port", port,
                             "--minimum-scope-revisions", checkpoint), capture_output=True, text=True, timeout=180)
    assert result.returncode == 2 and f"Recovered evidence prefix differs for {SCOPE}." in result.stderr, result.stderr
    assert "Uvicorn running" not in result.stderr


def anchored_paths(root, accepted, divergent, cases, shared, witness):
    reference = open_schema_journal(accepted, cases, None)
    _, export = reference.audit(prefix_revisions={})
    unmodified = root / "acknowledged.sqlite3"
    reference.ledger.backup(unmodified)
    checkpoint = root / "anchored.json"
    checkpoint.write_text(json.dumps(export))
    promoted = open_schema_journal(accepted, cases, checkpoint)
    try:
        open_schema_journal(divergent, cases, checkpoint)
    except ValueError as exc:
        assert "prefix" in str(exc) and SCOPE in str(exc), str(exc)
    else:
        raise AssertionError("A valid fork opened with a different approved prefix.")
    revision = export[SCOPE]["revision"]
    retraction = {key: value for key, value in shared.items() if key not in {"point", "rejected"}}
    assert promoted.append(SCOPE, {**retraction, "expected_revision": revision, "event_id": "recovery-retraction",
                                   "type": "retract", "target": "site-recovery-contradiction"})[0] == revision+1
    reopened = open_schema_journal(accepted, cases, checkpoint)
    assert reopened.audit()[SCOPE] == revision+1
    restored_revision, probability = read_query(reopened, cases, witness)
    assert restored_revision == revision+1 and probability is not None
    return unmodified, checkpoint, {"checkpoint": export, "legitimateContinuationRevision": revision+1,
                                    "restoredForecast": probability}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("baseline", "candidate"))
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    witness = json.loads((args.evidence / "witness.json").read_bytes())
    assert witness["digests"] == {name: digest(args.evidence / name) for name in witness["digests"]}
    assert witness["weights"] == digest(args.weights)
    manifest = args.evidence / "manifest.json"
    cases = load_cases(manifest, args.checkpoint, args.weights)
    with TemporaryDirectory(prefix="rtm-recovery-forks-") as directory:
        root = Path(directory)
        accepted, fork, shared, result = legacy_paths(root, args.evidence, cases, witness)
        if args.stage == "candidate":
            unmodified, checkpoint, verified = anchored_paths(root, accepted, fork, cases, shared, witness)
            # Free the resident reader before invoking the two real CLI processes in sequence.
            del cases
            gc.collect()
            base = ("--schema-manifest", manifest, "--checkpoint", args.checkpoint, "--memory-weights", args.weights)
            command = (sys.executable, "-m", "rtm_service", "audit-schema", "--db", unmodified, *base, "--with-prefixes")
            assert json.loads(subprocess.check_output(command, timeout=180)) == verified["checkpoint"]
            forbid_listener(root, base, fork, checkpoint)
            result.update(verified, forkRejectedBeforeListener=True)
    print(json.dumps({"run": 417, "stage": args.stage, **result, "approvedCustomerCases": 0}, indent=2))


if __name__ == "__main__":
    main()
