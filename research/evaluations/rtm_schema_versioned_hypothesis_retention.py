"""Exercise learned retention with bound request receipts and policy reads."""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory

from rtm_schema_dual_instruments import PROFILES, ScopeTrial, declaration
from rtm_schema_release import serve
from rtm_schema_versioned_execution import attempt_id, count, initialize, mcp_provider, openapi_provider, select_profile
from rtm_service.versioned_execution import collect_versioned_measurement, execute_versioned


ACTIVE_CASES = 280


@contextmanager
def providers(paths):
    with ExitStack() as stack:
        yield {name: stack.enter_context(factory(paths[name], evidence_scope=name, profile_routed=True))
               for name, factory in (("http", openapi_provider), ("mcp", mcp_provider))}


class BoundTrial(ScopeTrial):
    def __init__(self, read, write, transport, case):
        tool, self.snapshot, self.conditional, _ = transport
        super().__init__(read, write, tool, case, independent=True)
        self.policy = self.snapshot(self.query(0))["policy_version"]
        self.receipts = {}
        self.executions = 0
        self.record("initial-policy", "policy_epoch")

    def request(self, method, route, body=None, **settings):
        if route == "hypothesis-forecast":
            body = {"policy_version": self.policy, **body}
        return super().request(method, route, body, **settings)

    def record(self, identity, kind, *, expect=201, **data):
        if kind in ("observe", "probe"):
            receipt = self.receipts.pop(data["point"])
            identity = receipt["attempt"]
            assert receipt["outcome"] == data["rejected"]
            data["receipt"] = receipt
        return super().record(identity, kind, expect=expect, policy_version=self.policy, **data)

    def execute_point(self, index):
        self.executions += 1
        raw_query = {key: value for key, value in self.query(index).items() if key != "measurements"}

        def forecast(query):
            code, reply = self.request("POST", "versioned-forecast", query)
            assert code == 200, reply
            return reply

        result = execute_versioned(raw_query, attempt_id(self.name, self.executions), snapshot=self.snapshot,
                                   forecast=forecast, execute=self.conditional, evidence_scope=self.name)
        assert result["status"] == "completed", result
        self.receipts[index] = {key: value for key, value in result.items() if key != "forecast"}
        self.actuals[index] = result["outcome"]
        return result["outcome"]

    def acquire(self, *, verify_stale=False):
        while ticket := self.ticket("instrument-plan"):
            name = ticket["instrument"]

            def read(instrument, index):
                measurement = self.snapshot(self.query(index))
                return {"point": index, "policy_version": measurement["policy_version"],
                        "value": measurement["measurements"][instrument]}

            result = collect_versioned_measurement({"revision": self.revision, "policy_version": self.policy, "plan": ticket},
                                                   read=read)
            assert result["status"] == "completed", result
            values = result["readings"]
            stored = self.record(f"measure-{name}", "measure", instrument=name, readings=values,
                                 plan_sha256=ticket["plan_sha256"])
            if verify_stale:
                status, _ = self.request("POST", "events", {**stored, "event_id": "stale-measurement",
                                                            "expected_revision": self.revision})
                assert status == 409
            self.measured[name] = [reading["value"] for reading in values]


def retain(arm, path):
    arm.run_plan()
    held = sorted(set(range(len(arm.rows))) - arm.touched)
    stable = {point: arm.predict(point) for point in held}
    assert len(stable) >= 12 and all(reply["status"] == "tentative" for reply in stable.values())
    seed = min(arm.touched)
    for ordinal in range(len(arm.touched), ACTIVE_CASES):
        actual = arm.execute_point(seed)
        arm.record(f"repeated-{ordinal}", "observe", point=seed, rejected=actual)
    saved = {point: arm.predict(point) for point in held}
    assert saved == {point: {**reply, "revision": arm.revision} for point, reply in stable.items()}
    for point, reply in saved.items():
        actual = arm.execute_point(point)
        assert int(reply["probability"] >= .5) == actual, (point, reply, actual)
    assert count(path) == ACTIVE_CASES + len(held)
    return saved


def run(checkpoint, weights, commit):
    with TemporaryDirectory(prefix="rtm-policy-hypothesis-retention-") as directory:
        root = Path(directory)
        paths = {name: root / f"{name}.sqlite" for name in ("http", "mcp")}
        for path in paths.values():
            initialize(path, PROFILES)
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        database = root / "ledger.sqlite"
        manifest = root / "scopes.json"
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(arg for name in paths for arg in ("--versioned-execution-scope", name)))
        with providers(paths) as first:
            cases = {name: declaration(name, transport[0], 0) for name, transport in first.items()}
            for scope, _, _ in cases.values():
                scope.update(bind_policy_version=True, require_versioned_measurements=True, require_execution_receipts=True)
            manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
            with serve(root, options, database, viewer, executor, startup_timeout=180) as (process, read, write):
                arms = {name: BoundTrial(read, write, transport, cases[name]) for name, transport in first.items()}
                retained = {name: retain(arm, paths[name]) for name, arm in arms.items()}
                process.kill()
                assert process.wait(timeout=20) < 0

        reports = {}
        with providers(paths) as second, serve(root, options, database, viewer, executor, startup_timeout=180) as (_, _, write):
            for name, arm in arms.items():
                arm.writes = write
                assert {index: arm.predict(index) for index in retained[name]} == retained[name]
                index = next(iter(retained[name]))
                stale = {"policy_version": "older-policy", **arm.query(index)}
                assert arm.request("POST", "hypothesis-forecast", stale)[1]["status"] == "abstained"
                status, body = write.request("POST", f"/v2/schema-memories/{name}/hypothesis-forecast", arm.query(index))
                assert status == 200 and body["status"] == "abstained"
                forged = arm.query(index)
                forged["measurements"][arm.channels[0]] ^= 1
                assert arm.request("POST", "hypothesis-forecast", forged)[1]["status"] == "abstained"
                accepted = arm.revision
                old_policy = arm.policy
                select_profile(paths[name], 0, PROFILES[-1])
                arm.policy = second[name][1](arm.query(index))["policy_version"]
                assert arm.policy != old_policy
                arm.record("next-policy", "policy_epoch")
                assert arm.predict(index)["status"] == "abstained"
                assert arm.request("POST", "hypothesis-forecast", {"policy_version": old_policy, **arm.query(index)})[1]["status"] == "abstained"
                reports[name] = {"activeEventsBeforeRoll": ACTIVE_CASES, "retainedPredictions": len(retained[name]),
                                 "acceptedRevision": accepted, "restartEqual": True, "wrongInstrumentAbstained": True,
                                 "priorPolicyAbstained": True, "newPolicyStartsWithoutEvidence": True}
        audit = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema",
                                                    "--db", database, *common], timeout=180))
        assert audit == {name: arm.revision for name, arm in arms.items()}, audit
    return {"run": 457, "releaseCommit": commit, "providers": reports, "audit": audit, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.release_commit), indent=2, sort_keys=True))
