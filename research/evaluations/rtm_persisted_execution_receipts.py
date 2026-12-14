"""Recover committed provider receipts after the two services reopen their stores."""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory

from rtm_service.versioned_execution import execute_versioned, recover_versioned, request_identity
from rtm_schema_dual_instruments import HELD_PROFILES
from rtm_schema_release import API, append, event, serve
from rtm_schema_versioned_execution import attempt_id, count, initialize, mcp_provider, openapi_provider, select_profile


@contextmanager
def providers(paths):
    with ExitStack() as stack:
        yield {name: stack.enter_context(factory(paths[name], evidence_scope=name))
               for name, factory in (("http", openapi_provider), ("mcp", mcp_provider))}


def forecast(writer, name, envelope):
    status, result = writer.request("POST", f"{API}/{name}/versioned-forecast", envelope)
    assert status == 200, (status, result)
    return result


def run(checkpoint, weights):
    with TemporaryDirectory(prefix="rtm-persisted-receipts-") as temp:
        root = Path(temp)
        paths = {name: root / f"{name}.sqlite3" for name in ("http", "mcp")}
        for path in paths.values():
            initialize(path)
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        manifest, database = root / "scopes.json", root / "ledger.sqlite3"
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(arg for name in paths for arg in ("--versioned-execution-scope", name)))
        payload = {"profile": HELD_PROFILES[0], "bad": 1, "batch": 0, "kind": 0}
        queries, saved, scopes = {}, {}, []
        with providers(paths) as opened:
            for name, (tool, _, _, _) in opened.items():
                query = {"payload": {"batch": payload} if name == "mcp" else payload, "context": {},
                         "schema_sha256": tool[0].digest}
                queries[name] = query
                scopes.append({"name": name, "schema": tool[0].document, "compound": False,
                               "bind_policy_version": True, "require_execution_receipts": True,
                               "points": [{"payload": query["payload"], "context": {}}]})
            manifest.write_text(json.dumps({"scopes": scopes}))
            with serve(root, options, database, viewer, executor, startup_timeout=180) as (process, _, writer):
                for name, (tool, snapshot, execute, _) in opened.items():
                    query = queries[name]
                    version = snapshot(query)["policy_version"]
                    attempt = attempt_id(name, "durable-old-execution")
                    append(writer, name, event(tool[0], "epoch", 0, "policy_epoch", policy_version=version))

                    def lose_response(body, expected, key):
                        assert execute(body, expected, key)["status"] == "completed"
                        raise TimeoutError("Provider committed before the integrator received a response.")

                    try:
                        execute_versioned(query, attempt, snapshot=snapshot, forecast=lambda body: forecast(writer, name, body),
                                          execute=lose_response, evidence_scope=name)
                    except TimeoutError:
                        pass
                    else:
                        raise AssertionError("Expected response loss after the provider commit.")
                    assert count(paths[name], attempt) == 1 and count(paths[name]) == 1
                    saved[name] = (attempt, version)
                process.kill()
                assert process.wait(timeout=20) < 0

        for path in paths.values():
            select_profile(path, 0, HELD_PROFILES[1])
        with providers(paths) as reopened, serve(root, options, database, viewer, executor, startup_timeout=180) as (_, _, writer):
            reports = {}
            for name, (tool, snapshot, _, lookup) in reopened.items():
                query, (attempt, old_version) = queries[name], saved[name]
                new_version = snapshot(query)["policy_version"]
                assert new_version != old_version
                receipt = recover_versioned(attempt, old_version, lookup=lookup, query=query, evidence_scope=name)
                assert receipt["status"] == "completed" and receipt["outcome"] == 0
                assert receipt["request_sha256"] == request_identity(query["payload"], query["context"])
                entry = event(tool[0], attempt, 1, "observe", point=0, rejected=receipt["outcome"],
                              policy_version=old_version, receipt=receipt)
                append(writer, name, entry)
                assert writer.request("POST", f"{API}/{name}/events", entry) == (200, {"revision": 2, "replayed": True})
                append(writer, name, event(tool[0], "epoch-next", 2, "policy_epoch", policy_version=new_version))
                status, conflict = writer.request("POST", f"{API}/{name}/events",
                    {**entry, "expected_revision": 3, "policy_version": new_version})
                assert status == 409 and conflict["error"] == "event_conflict", (status, conflict)
                assert writer.request("POST", f"{API}/{name}/events", entry) == (200, {"revision": 2, "replayed": True})
                assert forecast(writer, name, {"attempt": attempt_id(name, "next-policy"), "policy_version": new_version,
                                               "forecast": query})["status"] == "abstained"
                assert count(paths[name]) == 1
                reports[name] = {"oldPolicy": old_version, "newPolicy": new_version, "recoveredOutcome": receipt["outcome"],
                                 "providerExecutions": 1, "duplicateOperations": 0, "newPolicyAbstained": True,
                                 "retaggedReceiptRejected": True}
        process = subprocess.run((sys.executable, "-m", "rtm_service", "audit-schema", "--db", str(database), *common),
                                 capture_output=True, text=True, check=True, timeout=180)
        audit = json.loads(process.stdout)
        assert audit == {name: 3 for name in paths}, audit
    return {"run": 443, "providers": reports, "audit": audit, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights), indent=2))
