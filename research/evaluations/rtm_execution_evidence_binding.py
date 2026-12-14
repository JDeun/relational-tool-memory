"""Replay provenance and manifest ordering against two real preview transports."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rtm_model.schema_manifest import load_cases
from rtm_service.versioned_execution import ToolProtocolError, execute_versioned, recover_versioned
from rtm_schema_release import API, event, serve
from rtm_workflow_regional_policy import attempt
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


class ReceiptTrial:
    def __init__(self, name, schema, provider, payloads):
        self.name, self.schema, self.provider, self.payloads = name, schema, provider, payloads
        self.route = f"{API}/{name}"
        self.version = provider["snapshot"](payloads[0])["policy_version"]
        self.revision = 0

    def query(self, point):
        return {"payload": self.payloads[point], "context": {}, "schema_sha256": self.schema.digest}

    def forecast(self, writer, body):
        code, result = writer.request("POST", self.route + "/versioned-forecast", body)
        assert code == 200 and result["revision"] == self.revision, (code, result)
        return result

    def predict(self, writer, point):
        return self.forecast(writer, {"attempt": attempt(self.name, "read", str(point)), "policy_version": self.version,
                                      "forecast": self.query(point)})

    def predictions(self, writer):
        return [self.predict(writer, point) for point in range(len(self.payloads))]

    def execute(self, writer, point, label, *, dispatch=None):
        return execute_versioned(self.query(point), attempt(self.name, label), evidence_scope=self.name,
            snapshot=lambda query: {"policy_version": self.provider["snapshot"](query["payload"])["policy_version"],
                                    "measurements": {}},
            forecast=lambda body: self.forecast(writer, body),
            execute=dispatch or (lambda query, version, key: self.provider["execute"](query["payload"], version, key)))

    def entry(self, receipt, point, *, kind="observe", **fields):
        return event(self.schema, receipt["attempt"], self.revision, kind, point=point, rejected=receipt["outcome"],
                     policy_version=self.version, receipt=receipt, **fields)

    def write(self, writer, entry, *, expected=201, error=None):
        status, result = writer.request("POST", self.route + "/events", entry)
        assert status == expected and (error is None or result["error"] == error), (status, result, entry)
        if status == 201:
            assert result["revision"] == self.revision + 1
            self.revision = result["revision"]
        return result

    def activate(self, writer, label):
        self.write(writer, event(self.schema, label, self.revision, "policy_epoch", policy_version=self.version))

    def validate(self, writer):
        self.activate(writer, "epoch")
        query = self.query(0)
        first = self.execute(writer, 0, "first")
        receipt = {key: value for key, value in first.items() if key != "forecast"}
        assert receipt["outcome"] == 0
        ordinary = self.entry(receipt, 0)
        baseline = self.predictions(writer)
        missing = {key: value for key, value in ordinary.items() if key != "receipt"}
        self.write(writer, missing, expected=409, error="execution_receipt_required")
        invalid = ({**ordinary, "point": 1}, {**ordinary, "event_id": "a"*64}, {**ordinary, "rejected": 1},
                   {**ordinary, "receipt": {**receipt, "scope": "other"}},
                   {**ordinary, "receipt": {**receipt, "policy_version": "other"}})
        for entry in invalid:
            self.write(writer, entry, expected=409, error="execution_receipt_conflict")
        assert self.predictions(writer) == baseline
        self.write(writer, ordinary)
        assert self.write(writer, ordinary, expected=200) == {"revision": self.revision, "replayed": True}

        def wrong_request(_query, version, key):
            return self.provider["execute"](self.payloads[1], version, key)

        try:
            self.execute(writer, 0, "wrong-provider-request", dispatch=wrong_request)
        except ToolProtocolError:
            pass
        else:
            raise AssertionError("The execution helper accepted another approved request.")

        code, ticket = writer.request("GET", self.route + "/probe")
        assert code == 200 and ticket["revision"] == self.revision and ticket["plan"], ticket
        point, plan = ticket["plan"]["point"], ticket["plan"]["plan_sha256"]
        execution = self.execute(writer, point, "probe")
        proof = {key: value for key, value in execution.items() if key != "forecast"}
        self.write(writer, self.entry(proof, point, kind="probe", plan_sha256=plan))

        count = self.provider["count"]()
        lost = attempt(self.name, "lost")

        def lose_response(body, version, key):
            assert self.provider["execute"](body["payload"], version, key)["status"] == "completed"
            raise TimeoutError("lost fixture response")

        try:
            self.execute(writer, 0, "lost", dispatch=lose_response)
        except TimeoutError:
            pass
        else:
            raise AssertionError("Expected the response to be lost.")
        recheck = recover_versioned(lost, self.version, lookup=self.provider["lookup"], query=query,
                                    evidence_scope=self.name)
        assert self.provider["count"]() == count + 1 and recheck["outcome"] == 0
        self.write(writer, self.entry(recheck, 0))

        correct = self.predictions(writer)
        assert any(result["status"] == "predicted" for result in correct)
        self.write(writer, event(self.schema, "contradiction", self.revision, "correct",
                                 policy_version=self.version, target=receipt["attempt"], rejected=1))
        assert all(result["status"] == "abstained" for result in self.predictions(writer))
        self.write(writer, event(self.schema, "restore", self.revision, "correct",
                                 policy_version=self.version, target=receipt["attempt"], rejected=recheck["outcome"]))
        assert self.predictions(writer) == [{**result, "revision": self.revision} for result in correct]
        self.write(writer, event(self.schema, "withdraw-recheck", self.revision, "retract",
                                 policy_version=self.version, target=recheck["attempt"]))

        old = self.execute(writer, 0, "unrecorded-old")
        old_receipt = {key: value for key, value in old.items() if key != "forecast"}
        count = self.provider["count"]()

        def change_policy(body, version, key):
            assert self.provider["configure"](4, False) == {"configured": True}
            return self.provider["execute"](body["payload"], version, key)

        conflict = self.execute(writer, 0, "policy-race", dispatch=change_policy)
        assert conflict["status"] == "policy_changed" and self.provider["count"]() == count
        assert self.provider["lookup"](conflict["attempt"]) is None
        self.version = conflict["policy_version"]
        self.activate(writer, "next-epoch")
        assert all(result["status"] == "abstained" for result in self.predictions(writer))
        self.write(writer, self.entry(receipt, 0), expected=409, error="event_conflict")
        self.write(writer, self.entry(old_receipt, 0), expected=409, error="execution_receipt_conflict")
        arrival = self.execute(writer, 0, "fresh")
        self.write(writer, self.entry({key: value for key, value in arrival.items() if key != "forecast"}, 0))
        return {"rejectedEntriesBeforeObservation": 6, "wrongProviderRequestRejected": True, "confirmedProbes": 1,
                "recoveredByLookup": 1, "providerExecutionsRepeated": 0, "restoredAfterCorrection": len(correct),
                "interruptedByPolicyChange": 1, "retaggedOldReceiptRejected": True, "revision": self.revision}


def run(checkpoint, weights, *, candidate=False):
    with TemporaryDirectory(prefix="rtm-execution-binding-") as folder, ExitStack() as stack:
        directory = Path(folder)
        manifest_report = check_manifest(directory)
        if candidate:
            assert all(row["configured"] == {"guarded": True, "legacy": False} for row in manifest_report), manifest_report
        tools = {name: stack.enter_context(transport(regional=True, execution_receipts=candidate))
                 for name, transport in (("openapi", openapi), ("mcp", mcp))}
        scopes, requests = [], {}
        for name, (schema, _) in tools.items():
            affected = "amber" if name == "openapi" else "slate"
            amounts = (1, 10, 2, 5, 8) if candidate else (1, 10)
            requests[name] = [request_payload(name, amount, affected, site="north") for amount in amounts]
            scopes.append({"name": name, "schema": schema.document, "bind_policy_version": True, "compound": False,
                           "points": [{"payload": payload, "context": {}} for payload in requests[name]]})
            if candidate:
                scopes[-1]["require_execution_receipts"] = True
        manifest = directory / "scopes.json"
        manifest.write_text(json.dumps({"scopes": scopes}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (directory / "viewer").write_text(viewer)
        (directory / "executor").write_text(executor)
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(arg for name in tools for arg in ("--versioned-execution-scope", name)))
        ledger = directory / "ledger.sqlite3"
        with serve(directory, options, ledger, viewer, executor, startup_timeout=180) as (process, _, writer):
            if not candidate:
                reports = {name: baseline(writer, name, schema, requests[name], provider)
                           for name, (schema, provider) in tools.items()}
                return {"run": 440, "manifest": manifest_report, "providers": reports, "approvedCustomerCases": 0}
            trials = {name: ReceiptTrial(name, schema, provider, requests[name]) for name, (schema, provider) in tools.items()}
            reports = {name: trial.validate(writer) for name, trial in trials.items()}
            before = {name: trial.predictions(writer) for name, trial in trials.items()}
            process.kill()
            assert process.wait(timeout=20) < 0
        with serve(directory, options, ledger, viewer, executor, startup_timeout=180) as (_, _, writer):
            assert {name: trial.predictions(writer) for name, trial in trials.items()} == before
        result = subprocess.run((sys.executable, "-m", "rtm_service", "audit-schema", "--db", str(ledger), *common),
                                check=True, capture_output=True, text=True)
        audit = json.loads(result.stdout)
        assert audit == {name: trial.revision for name, trial in trials.items()}, audit
    return {"run": 441, "manifest": manifest_report, "providers": reports, "audit": audit,
            "forecastsAfterRestart": sum(map(len, before.values())), "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--candidate", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, candidate=args.candidate), indent=2))
