"""Replay provenance and manifest ordering against two real preview transports."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rtm_model.schema_manifest import load_cases
from rtm_schema_release import API, event, serve
from rtm_workflow_payload_transports import mcp, openapi, request_payload


def check_manifest(directory):
    scope = {"schema": {"type": "integer"}, "compound": False,
             "points": [{"payload": 1, "context": {}}, {"payload": 4, "context": {}}],
             "instrumentation": {"purpose": "Check quota", "channels": {"limit": "quota", "display": "label"}},
             "bind_policy_version": True}
    guarded = {**scope, "name": "guarded", "require_versioned_measurements": True}
    legacy = {**scope, "name": "legacy"}
    manifest = directory / "ordered-scopes.json"
    results = []
    for scopes in ((guarded, legacy), (legacy, guarded)):
        manifest.write_text(json.dumps({"scopes": scopes}))
        with patch("rtm_model.schema_manifest.PersistentRTM.load", return_value=object()):
            cases = load_cases(manifest, None, None)
        results.append({"order": [scope["name"] for scope in scopes],
                        "configured": {name: memory.require_versioned_measurements for name, (_, memory) in cases.items()}})
    return results


def baseline(writer, name, schema, payloads, provider):
    route = f"{API}/{name}/events"
    version = provider["snapshot"](payloads[0])["policy_version"]
    status, outcome = writer.request("POST", route, event(schema, "epoch", 0, "policy_epoch", policy_version=version))
    assert status == 201, outcome
    actual = provider["execute"](payloads[0], version, "a"*64)
    other = provider["execute"](payloads[1], version, "b"*64)
    assert actual["status"] == other["status"] == "completed" and actual["outcome"] != other["outcome"]
    late = event(schema, "other-point", 1, "observe", point=1, rejected=actual["outcome"], policy_version=version)
    swapped, data = writer.request("POST", route, late)
    assert swapped == 201, data
    duplicate, data = writer.request("POST", route, {**late, "expected_revision": 2, "event_id": "another-event"})
    assert duplicate == 201, data
    return {"executedOutcome": actual["outcome"], "otherPointOutcome": other["outcome"],
            "wrongPointAccepted": True, "reassignedEventAccepted": True, "providerOperations": provider["count"]()}


def run(checkpoint, weights):
    with TemporaryDirectory(prefix="rtm-execution-binding-") as folder, ExitStack() as stack:
        directory = Path(folder)
        manifest_report = check_manifest(directory)
        tools = {name: stack.enter_context(transport(regional=True))
                 for name, transport in (("openapi", openapi), ("mcp", mcp))}
        scopes, requests = [], {}
        for name, (schema, _) in tools.items():
            affected = "amber" if name == "openapi" else "slate"
            requests[name] = [request_payload(name, amount, affected, site="north") for amount in (1, 10)]
            scopes.append({"name": name, "schema": schema.document, "bind_policy_version": True, "compound": False,
                           "points": [{"payload": payload, "context": {}} for payload in requests[name]]})
        manifest = directory / "scopes.json"
        manifest.write_text(json.dumps({"scopes": scopes}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (directory / "viewer").write_text(viewer)
        (directory / "executor").write_text(executor)
        options = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest),
                   *(arg for name in tools for arg in ("--versioned-execution-scope", name)))
        with serve(directory, options, directory / "ledger.sqlite3", viewer, executor, startup_timeout=180) as (_, _, writer):
            reports = {name: baseline(writer, name, schema, requests[name], provider)
                       for name, (schema, provider) in tools.items()}
    return {"run": 440, "manifest": manifest_report, "providers": reports, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights), indent=2))
