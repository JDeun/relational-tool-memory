"""Compare warmed revision reads on a valid journal with controlled long histories."""

import argparse
import json
import secrets
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from http.client import HTTPConnection
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from threading import Barrier
from time import perf_counter

from rtm_schema_release import API, append, serve
from rtm_schema_typed_execution import (
    VERSION,
    actual,
    execution_event,
    provider_db,
    query,
    token,
)
from rtm_schema_typed_temporal import (
    FAULTS,
    SCOPES,
    declaration,
    finish,
    prepare,
    providers,
    replace_documents,
    temporal,
)
from rtm_typed_failure_training import digest
from rtm_typed_temporal_soak import QUERIES, read_cases, request_data

from rtm_model.schema_journal import validate_event
from rtm_service.ledger import Ledger, canonical
from rtm_service.versioned_execution import request_identity

RUN = 515
BASE = "97ad10228d9b70bf41f73c032fcf3f399cab58d6"
SIZES = {"typed-persistent-mcp-json": 32, "typed-persistent-mcp-csv": 1024,
         "typed-persistent-http-json": 4096, "typed-persistent-http-csv": 16384}
SMALL = min(SIZES, key=SIZES.get)
LARGE = max(SIZES, key=SIZES.get)
MUTATING = (LARGE, SMALL)


def audit(database, common):
    call = subprocess.run((sys.executable, "-m", "rtm_service", "audit-schema", "--db", str(database), *common),
                          capture_output=True, text=True, check=True, timeout=180)
    return json.loads(call.stdout)


def append_fixture_history(database):
    """Materialize repeat observations of an already corroborated, approved result."""
    ledger = Ledger(database)
    fixtures = {}
    with ledger.connect(write=True) as db:
        for scope, size in SIZES.items():
            revision, state = ledger.read(db, scope)
            assert state["policy_versions"] == [VERSION] and state["temporal"]["phase"] == "active"
            assert len(state["evidence"]) < size
            point = 4
            assert {record.get("failure_code") for _, record in state["evidence"] if record["point"] == point} == {"limit"}
            identity = request_identity(query(point)["payload"], {})
            while len(state["evidence"]) < size:
                event_id = token(scope, f"synthetic-history-{revision}")
                receipt = {"scope": scope, "attempt": event_id, "request_sha256": identity, "policy_version": VERSION,
                           "status": "completed", "outcome": 1, "failure_code": "limit"}
                event = validate_event(execution_event(receipt, revision, "observe", point=point))
                encoded = canonical(event)
                revision += 1
                db.execute("INSERT INTO events(name, revision, event_id, digest, payload) VALUES (?,?,?,?,?)",
                           (scope, revision, event_id, sha256(encoded.encode()).hexdigest(), encoded))
                state["evidence"].append([event_id, {"point": point, "kind": "observation", "rejected": 1, "failure_code": "limit"}])
                state["revision"] += 1
            encoded = canonical(state)
            db.execute("UPDATE memories SET revision=?, state=? WHERE name=?", (revision, encoded, scope))
            fixtures[scope] = {"active": size, "revision": revision, "snapshotSha256": sha256(encoded.encode()).hexdigest()}
    return fixtures


def request(connection, token_value, scope, path, point):
    body = json.dumps(request_data(scope, path, point))
    connection.request("POST", f"{API}/{scope}/{path}", body, {
        "Authorization": f"Bearer {token_value}", "Content-Type": "application/json"})
    response = connection.getresponse()
    payload = response.read()
    assert response.status == 200, (scope, path, response.status, payload)
    return json.loads(payload)


def timings(values):
    values = sorted(values)
    return {"count": len(values), "medianMs": median(values), "p95Ms": values[ceil(.95 * len(values)) - 1]}


def measure(reader):
    warm = {}
    for scope in SIZES:
        with closing(HTTPConnection(reader.host, reader.port, timeout=15)) as connection:
            expected = request(connection, reader.token, scope, "execution-outcome", 4)
            for _ in range(12):
                assert request(connection, reader.token, scope, "execution-outcome", 4) == expected
            samples = []
            for _ in range(300):
                start = perf_counter()
                obtained = request(connection, reader.token, scope, "execution-outcome", 4)
                samples.append((perf_counter() - start) * 1000)
                assert obtained == expected
        warm[scope] = timings(samples)
    return warm


def read_state(client):
    return {scope: {"temporal": temporal(client, scope), "queries": list(read_cases(client, scope).values())} for scope in SIZES}


def concurrent(reader, writer, tools, provider, proofs):
    expected = {}
    write_times = {scope: [] for scope in MUTATING}
    cases = [(scope, path, point) for scope in SIZES for path, point in QUERIES]
    gate = Barrier(5, timeout=120)
    rounds = 12

    def get_revision(scope):
        for (path, point), value in read_cases(writer, scope).items():
            expected[scope, path, point, value["revision"]] = value

    for scope in SIZES:
        get_revision(scope)

    def mutations():
        receipts = {}
        for turn in range(rounds):
            gate.wait()
            scope = MUTATING[turn % len(MUTATING)]
            invalid = turn // len(MUTATING) % 2 == 0
            replace_documents(provider, scope, (4,), defects_code=1 if invalid else 2)
            evidence = actual(tools, scope, 4, f"scale-proof-{turn}", scopes=SCOPES)
            revision = temporal(writer, scope)["revision"]
            receipt = execution_event(evidence, revision, "correct", target=proofs[scope])
            start = perf_counter()
            append(writer, scope, receipt)
            write_times[scope].append((perf_counter() - start) * 1000)
            get_revision(scope)
            assert temporal(writer, scope)["phase"] == ("invalidated" if invalid else "active")
            receipts[scope] = receipt
            gate.wait()
        return receipts

    def reads(offset):
        seen = []
        with closing(HTTPConnection(reader.host, reader.port, timeout=20)) as connection:
            for turn in range(rounds):
                gate.wait()
                for index in range(24):
                    scope, path, point = cases[(turn + index + offset) % len(cases)]
                    result = request(connection, reader.token, scope, path, point)
                    seen.append((scope, path, point, result))
                gate.wait()
        return seen

    with ThreadPoolExecutor(5) as pool:
        process = pool.submit(mutations)
        pending = [pool.submit(reads, index) for index in range(4)]
        receipts = process.result(timeout=600)
        observed = [row for future in pending for row in future.result(timeout=600)]
    mismatches = sum(result != expected.get((scope, path, point, result["revision"])) for scope, path, point, result in observed)
    return {"observations": len(observed), "mismatches": mismatches, "writes": {scope: timings(values) for scope, values in write_times.items()},
            "observedRevisions": len({(scope, result["revision"]) for scope, _, _, result in observed})}, receipts


def audit_small(database, root, common):
    copy = root / "small-audit.db"
    Ledger(database).backup(copy)
    ledger = Ledger(copy)
    retained = [scope for scope, size in SIZES.items() if size <= 1024]
    with ledger.connect(write=True) as db:
        for scope in set(SIZES) - set(retained):
            db.execute("DELETE FROM events WHERE name=?", (scope,))
            db.execute("DELETE FROM memories WHERE name=?", (scope,))
    manifest = root / "small-manifest.json"
    manifest.write_text(json.dumps({"scopes": [declaration(scope) for scope in retained]}))
    return audit(copy, (*common, "--schema-manifest", str(manifest)))


def run(checkpoint, weights, release):
    with TemporaryDirectory(prefix="rtm-indexed-reads-") as directory:
        root = Path(directory)
        provider, database, manifest = root / "provider.db", root / "ledger.db", root / "scopes.json"
        provider_db(provider, scopes={scope: SCOPES[scope] for scope in SIZES}, faults=FAULTS)
        manifest.write_text(json.dumps({"scopes": [declaration(scope) for scope in SIZES]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights))
        binding = (*common, "--schema-manifest", str(manifest))
        options = (*binding, *(arg for scope in SIZES for arg in ("--versioned-execution-scope", scope)))
        with providers(provider) as tools:
            with serve(root, options, database, viewer, executor, startup_timeout=180) as (_, _, writer):
                prepared = {scope: prepare(writer, tools, provider, scope) for scope in SIZES}
                positioned = {scope: finish(writer, tools, provider, scope, prepared[scope]) for scope in SIZES}
            proof_ids = {scope: next(item["event"]["event_id"] for item in positioned[scope]["records"]
                                     if item["purpose"] == "confirmed-0") for scope in MUTATING}
            native_audit = audit(database, binding)
            assert native_audit == {scope: positioned[scope]["final"]["revision"] for scope in SIZES}
            fixtures = append_fixture_history(database)
            with serve(root, options, database, viewer, executor, startup_timeout=180) as (process, _, reader):
                warm = measure(reader)
                with serve(root, options, database, viewer, executor, startup_timeout=180) as (_, _, writer):
                    mixed, receipts = concurrent(reader, writer, tools, provider, proof_ids)
                    saved = read_state(reader)
                process.kill()
                assert process.wait(timeout=20) < 0
            before = perf_counter()
            with serve(root, options, database, viewer, executor, startup_timeout=180) as (_, _, restarted):
                recovery = read_state(restarted)
                recovery_seconds = perf_counter() - before
                replayed = {scope: append(restarted, scope, receipt, expected=200) for scope, receipt in receipts.items()}
            final_audit = audit_small(database, root, common)
    assert saved == recovery and mixed["mismatches"] == 0
    assert final_audit == {scope: saved[scope]["temporal"]["revision"] for scope in (SMALL, "typed-persistent-mcp-csv")}
    assert replayed == {scope: {"revision": saved[scope]["temporal"]["revision"], "replayed": True} for scope in MUTATING}
    return {"run": RUN, "releaseCommit": release, "memoryWeightsSha256": digest(weights), "fixtures": fixtures,
            "nativeAudit": native_audit, "smallFinalAudit": final_audit, "warm": warm, "concurrent": mixed,
            "recoverySeconds": recovery_seconds, "saved": saved, "recovered": recovery, "replay": replayed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.release_commit), indent=2, sort_keys=True))
