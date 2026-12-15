"""Recover a discriminating experiment and fence the next provider policy."""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from rtm_service.shadow import RECEIPT_DISPATCH_COMPARISON
from rtm_service.versioned_execution import execute_versioned, recover_versioned
from rtm_field_attestation_fixture import digest, dump
from rtm_schema_receipt_utility import checked_utility
from rtm_schema_release import API, append, event, serve
from rtm_schema_versioned_execution import (
    HELD_PROFILES, VersionedCaptureTrial, attempt_id, count, initialize, mcp_provider, openapi_provider, select_profile,
)


GRID = ((0, 1), (0, 5), (1, 0), (3, 0), (3, 2), (3, 3), (3, 5), (4, 2))
SEED = (2, 3, 5)
HELD = ((1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (3, 1), (3, 4), (4, 0), (4, 1), (4, 3), (4, 4), (4, 5))


@contextmanager
def providers(paths):
    with ExitStack() as stack:
        yield {name: stack.enter_context(provider(paths[name], evidence_scope=name))
               for name, provider in (("http", openapi_provider), ("mcp", mcp_provider))}


class Arm:
    def __init__(self, name, schema, writer, transport):
        self.name, self.schema, self.writer = name, schema, writer
        _, self.provider_snapshot, self.perform, self.lookup = transport
        self.revision = 0
        self.policy = self.snapshot(self.query(GRID[0]))["policy_version"]

    def query(self, point):
        bad, batch = point
        payload = {"profile": HELD_PROFILES[0], "bad": bad, "batch": batch, "kind": 0}
        if self.name == "mcp":
            payload = {"batch": payload}
        return {"schema_sha256": self.schema.digest, "payload": payload, "context": {}}

    def snapshot(self, query):
        return {"policy_version": self.provider_snapshot(query)["policy_version"], "measurements": {}}

    def forecast(self, envelope):
        status, result = self.writer.request("POST", f"{API}/{self.name}/versioned-forecast", envelope)
        assert status == 200, result
        return result

    def execute(self, query, label, *, forecast=None, dispatch=None):
        return execute_versioned(query, attempt_id(self.name, label), snapshot=self.snapshot,
                                 forecast=forecast or self.forecast, execute=dispatch or self.perform,
                                 evidence_scope=self.name)

    def record(self, label, kind, **details):
        entry = event(self.schema, label, self.revision, kind, policy_version=self.policy, **details)
        self.revision = append(self.writer, self.name, entry)["revision"]
        return entry

    def outcome(self, result, point, kind, **details):
        proof = {key: value for key, value in result.items() if key != "forecast"}
        return self.record(proof["attempt"], kind, point=point, rejected=proof["outcome"], receipt=proof, **details)

    def probe(self):
        status, result = self.writer.request("GET", f"{API}/{self.name}/probe")
        assert status == 200 and result["revision"] == self.revision
        return result["plan"]


def learn_to_intervention(name, schema, writer, provider, path):
    arm = Arm(name, schema, writer, provider)
    arm.record("initial-policy", "policy_epoch")
    for point in SEED:
        arm.outcome(arm.execute(arm.query(GRID[point]), f"seed-{point}"), point, "observe")
    bridge = arm.probe()
    assert bridge["point"] == 4 and bridge["discriminating"] is False, bridge
    received = arm.execute(arm.query(GRID[4]), "bridge")
    arm.outcome(received, 4, "probe", plan_sha256=bridge["plan_sha256"])
    assert all(arm.forecast({"forecast": arm.query(point), "policy_version": arm.policy,
                            "attempt": attempt_id(name, "before-split", point)})["status"] == "abstained" for point in HELD)
    plan = arm.probe()
    assert plan["point"] == 7 and "discriminating" not in plan, plan

    def drop_after_commit(query, version, identifier):
        assert arm.perform(query, version, identifier)["status"] == "completed"
        raise TimeoutError("Response lost after the controlled provider commit.")

    try:
        arm.execute(arm.query(GRID[7]), "lost-split", dispatch=drop_after_commit)
    except TimeoutError:
        pass
    else:
        raise AssertionError("Expected an interruption after the provider committed.")
    assert count(path, attempt_id(name, "lost-split")) == 1
    return arm.revision, plan


def finish(arm, path, saved, reads, capture):
    arm.revision, old_plan = saved
    assert arm.probe() == old_plan
    identifier = attempt_id(arm.name, "lost-split")
    recovered = recover_versioned(identifier, arm.policy, lookup=arm.lookup,
                                  query=arm.query(GRID[7]), evidence_scope=arm.name)
    entry = arm.outcome(recovered, 7, "probe", plan_sha256=old_plan["plan_sha256"])
    assert arm.writer.request("POST", f"{API}/{arm.name}/events", entry) == (
        200, {"replayed": True, "revision": arm.revision})
    assert count(path, identifier) == 1
    captured = SimpleNamespace(name=arm.name, reads=reads, writes=arm.writer)

    def dispatch(query, version, key):
        capture.dispatch(captured, version, key)
        return arm.perform(query, version, key)

    for index, point in enumerate(HELD):
        result = arm.execute(arm.query(point), f"held-{index}",
                             forecast=lambda body: capture.forecast(captured, body, reference_ppm=500_000),
                             dispatch=dispatch)
        probability = result["forecast"]["probability"]
        assert int(probability >= .5) == result["outcome"], result
        capture.outcome(captured, result)

    def race(query, version, key):
        select_profile(path, 0, HELD_PROFILES[-1])
        return arm.perform(query, version, key)

    race_result = arm.execute(arm.query(GRID[7]), "changed-during-execution", dispatch=race)
    assert race_result["status"] == "policy_changed" and count(path, race_result["attempt"]) == 0
    arm.policy = race_result["policy_version"]
    arm.record("next-policy", "policy_epoch")
    assert arm.forecast({"attempt": attempt_id(arm.name, "new-policy-read"), "policy_version": arm.policy,
                         "forecast": arm.query(HELD[0])})["status"] == "abstained"
    old_receipt = {**entry, "event_id": attempt_id(arm.name, "misplaced-execution"), "expected_revision": arm.revision}
    status, result = arm.writer.request("POST", f"{API}/{arm.name}/events", old_receipt)
    assert status == 409 and result["error"] == "evidence_policy_version_conflict", result
    status, result = arm.writer.request("POST", f"{API}/{arm.name}/events", {**old_receipt, "policy_version": arm.policy})
    assert status == 409 and result["error"] == "execution_receipt_conflict", result
    return {"predictions": len(HELD), "recoveredExactlyOnce": True, "policyRaceFenced": True,
            "retaggedEvidenceRejected": True, "revision": arm.revision}


def run(checkpoint, weights, commit):
    with TemporaryDirectory(prefix="rtm-probe-path-receipts-") as directory:
        root = Path(directory)
        paths = {name: root / f"{name}.sqlite3" for name in ("http", "mcp")}
        for path in paths.values():
            initialize(path)
        tokens = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(tokens[0])
        (root / "executor").write_text(tokens[1])
        manifest = root / "manifest.json"
        ledger = root / "ledger.sqlite3"
        capture = VersionedCaptureTrial(root, commit, paths, external_reference=digest(b"rtm/452/neutral"),
                                        comparison=RECEIPT_DISPATCH_COMPARISON)
        common = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", manifest)
        options = (*common, "--shadow-config", capture.config,
                   *(arg for name in paths for arg in ("--versioned-execution-scope", name)))
        with providers(paths) as first:
            scopes = []
            for name, transport in first.items():
                schema = transport[0][0]
                arm = Arm(name, schema, None, transport)
                scopes.append({"name": name, "schema": schema.document, "compound": False, "bounded_forecast": True,
                               "allow_probe_paths": True, "bind_policy_version": True, "require_execution_receipts": True,
                               "points": [{key: value for key, value in arm.query(point).items() if key != "schema_sha256"}
                                          for point in GRID]})
            manifest.write_bytes(dump({"scopes": scopes}))
            with serve(root, options, ledger, *tokens, startup_timeout=180) as (process, _, writer):
                pending = {name: learn_to_intervention(name, transport[0][0], writer, transport, paths[name])
                           for name, transport in first.items()}
                process.kill()
                assert process.wait(timeout=20) < 0
        with providers(paths) as reopened, serve(root, options, ledger, *tokens, startup_timeout=180) as (_, reads, writes):
            reports = {name: finish(Arm(name, transport[0][0], writes, transport), paths[name], pending[name], reads, capture)
                       for name, transport in reopened.items()}
        audit = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema",
                                                    "--db", ledger, *common], timeout=180))
        assert audit == {name: row["revision"] for name, row in reports.items()}, audit
        scored = checked_utility(capture, root / "shadow.sqlite3")
        return {"run": 452, "releaseCommit": commit, "providers": reports, "audit": audit,
                "fieldScores": scored, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.release_commit), indent=2, sort_keys=True))
