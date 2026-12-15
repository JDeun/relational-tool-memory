"""Exercise executed-stage readings through the shipped versioned evidence service."""

import argparse
import json
import secrets
import sqlite3
import subprocess
import sys
from contextlib import ExitStack, closing, contextmanager
from copy import deepcopy
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from rtm_learned_source_acquisition import seal
from rtm_schema_dual_instruments import MATCHED_WIDTH_PROFILES, declaration
from rtm_schema_release import event, serve
from rtm_schema_versioned_execution import (
    attempt_id,
    initialize,
    mcp_provider,
    openapi_provider,
)
from rtm_schema_versioned_hypothesis_retention import BoundTrial

from rtm_service.ledger import Ledger
from rtm_service.versioned_execution import (
    ToolProtocolError,
    collect_versioned_measurement,
    recover_executed_stage,
    recover_versioned,
)


@contextmanager
def providers(paths):
    with ExitStack() as stack:
        yield {name: stack.enter_context(factory(paths[name], evidence_scope=name, profile_routed=True, stage_receipts=True))
               for name, factory in (("http", openapi_provider), ("mcp", mcp_provider))}


def flip_stage(path):
    with closing(sqlite3.connect(path)) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE settings SET gate_a = 1 - gate_a WHERE kind = 0")
        db.execute("UPDATE active SET version = version + 1 WHERE kind = 0")
        db.commit()


class ExecutedStageTrial(BoundTrial):
    def __init__(self, reader, writer, transport, case):
        self.provider_snapshot = transport[1]
        self.lookup = transport[3]
        self.execute_stage = transport[4]
        self.stage_calls = 0
        self.bindings_checked = 0
        self.version_conflicts = 0
        super().__init__(reader, writer, (transport[0], self.stage_snapshot, transport[2], transport[3]), case)

    def stage_snapshot(self, query):
        version = self.provider_snapshot(query)["policy_version"]
        index = self.payloads.index(query["payload"])
        return {"policy_version": version, "measurements": {key: values[index] for key, values in self.measured.items()}}

    def read_stage(self, instrument, index, *, required_version=None):
        probe = self.query(index)
        probe.pop("measurements")
        probe = deepcopy(probe)
        body = probe["payload"]["batch"] if self.nesting else probe["payload"]
        body["bad"] = 0
        version = required_version if required_version is not None else self.provider_snapshot(probe)["policy_version"]
        self.stage_calls += 1
        attempt = attempt_id(self.name, "executed-stage", self.stage_calls, version, index)
        executed = self.execute_stage(probe, version, attempt)
        if executed.get("status") == "policy_changed":
            conflict = recover_versioned(attempt, version, lookup=lambda _: executed, query=probe, evidence_scope=self.name)
            assert conflict["status"] == "policy_changed" and self.lookup(attempt) is None
            self.version_conflicts += 1
            return {"point": index, "policy_version": conflict["policy_version"], "status": "policy_changed"}
        stored = self.lookup(attempt)
        assert executed == stored
        confirmed = recover_executed_stage(attempt, version, index, instrument, lookup=lambda _: stored,
                                          query=probe, evidence_scope=self.name)
        if self.stage_calls == 1:
            altered = deepcopy(probe)
            changed = altered["payload"]["batch"] if self.nesting else altered["payload"]
            changed["bad"] = 1
            for query, scope in ((altered, self.name), (probe, "other-scope")):
                try:
                    recover_executed_stage(attempt, version, index, instrument, lookup=lambda _: stored, query=query, evidence_scope=scope)
                except ToolProtocolError:
                    self.bindings_checked += 1
            assert self.bindings_checked == 2
        return confirmed

    def acquire(self, *, verify_stale=False):
        while plan := self.ticket("instrument-plan"):
            instrument = plan["instrument"]
            ticket = {"revision": self.revision, "policy_version": self.policy, "plan": plan}
            packet = collect_versioned_measurement(ticket, read=self.read_stage)
            assert packet.pop("status") == "completed"
            assert packet.pop("policy_version") == self.policy
            recorded = self.record(f"stage-measurement-{instrument}-{self.revision}", "measure", **packet)
            if verify_stale:
                response = self.request("POST", "events", {**recorded, "expected_revision": self.revision, "event_id": f"stale-{self.revision}"})
                assert response[0] == 409
            self.measured[instrument] = [reading["value"] for reading in packet["readings"]]

    def activate_current_policy(self):
        version = self.provider_snapshot(self.query(0))["policy_version"]
        assert version != self.policy
        self.policy = version
        self.measured.clear()
        self.probes.clear()
        self.actuals.clear()
        self.touched.clear()
        self.receipts.clear()
        self.record(f"new-version-{version}", "policy_epoch")


def holdout(arm):
    arm.run_plan()
    unseen = [index for index, row in enumerate(arm.rows) if row["bad"] and index not in arm.touched]
    assert len(unseen) >= 12 and arm.probes
    predicted = {index: arm.predict(index) for index in unseen}
    commitment = seal(predicted)
    actual = {index: arm.execute_point(index) for index in unseen}
    assert all(item["status"] == "tentative" and item["instruments"] == sorted(arm.channels) for item in predicted.values()), (
        arm.name, arm.policy, predicted[unseen[0]], len(arm.probes), sorted(arm.measured))
    assert all(int(predicted[index]["probability"] >= .5) == actual[index] for index in unseen)
    forged = arm.query(unseen[0])
    first = arm.channels[0]
    forged["measurements"][first] ^= 1
    assert arm.request("POST", "hypothesis-forecast", forged)[1]["status"] == "abstained"
    last = arm.probes[-1]
    arm.record(f"reverse-{arm.revision}", "correct", target=last["event_id"], rejected=1 - last["rejected"])
    changed = sum(arm.predict(index).get("probability") != item["probability"] for index, item in predicted.items())
    assert changed > 0
    verified = arm.execute_point(last["point"])
    assert verified == last["rejected"]
    arm.record(f"restore-{arm.revision}", "correct", target=last["event_id"], rejected=verified)
    restored = {index: arm.predict(index) for index in unseen}
    assert restored == {index: {**item, "revision": arm.revision} for index, item in predicted.items()}
    return {"policyVersion": arm.policy, "held": len(unseen), "probes": len(arm.probes), "falseReadingAbstained": True,
            "changedOnCorrection": changed, "commitment": commitment, "predictions": predicted, "actual": actual,
            "brier": mean((predicted[i]["probability"] - actual[i]) ** 2 for i in unseen)}, restored


def interrupt_measurement(arm, path, ledger):
    flip_stage(path)
    previous = arm.policy
    probe = arm.probes[-1]
    arm.activate_current_policy()
    assert arm.predict(0)["status"] == "abstained"
    stale = {**probe, "expected_revision": arm.revision, "event_id": f"stale-receipt-{arm.revision}"}
    assert arm.request("POST", "events", stale)[0] == 409
    arm.observe(6)
    arm.observe(30)
    plan = arm.ticket("instrument-plan")
    assert plan is not None
    saved = ledger.get(arm.name)
    collected = []

    def race(instrument, index):
        if index == 1:
            flip_stage(path)
        result = arm.read_stage(instrument, index, required_version=arm.policy)
        collected.append(result)
        return result

    ticket = {"revision": arm.revision, "policy_version": arm.policy, "plan": plan}
    result = collect_versioned_measurement(ticket, read=race)
    assert result["status"] == "policy_changed" and "readings" not in result and len(collected) == 2
    assert collected[-1] == {"point": 1, "policy_version": result["policy_version"], "status": "policy_changed"}
    assert arm.version_conflicts == 1
    mixed = [collected[0], *(arm.read_stage(plan["instrument"], i) for i in range(1, plan["point_count"]))]
    body = event(arm.schema, "mixed-executed-stage-readings", arm.revision, "measure", instrument=plan["instrument"],
                 plan_sha256=plan["plan_sha256"], readings=mixed, policy_version=arm.policy)
    status, response = arm.request("POST", "events", body)
    assert (status, response["error"]) == (409, "measurement_policy_changed") and ledger.get(arm.name) == saved
    arm.activate_current_policy()
    status, _ = arm.request("POST", "events", {**body, "event_id": "old-stage-plan", "expected_revision": arm.revision,
                                               "policy_version": arm.policy})
    assert status == 409
    return {"previousVersion": previous, "interruptedVersion": ticket["policy_version"], "readingsBeforeDiscard": len(collected),
            "currentVersion": arm.policy, "partialReadingsExcluded": True, "mixedReadingRejected": True,
            "priorExecutionRejected": True, "oldPlanRejected": True, "valuelessPreExecutionConflict": True}


def run(checkpoint, weights, commit):
    with TemporaryDirectory(prefix="rtm-executed-provenance-") as directory:
        root = Path(directory)
        paths = {name: root / f"{name}.sqlite" for name in ("http", "mcp")}
        for path in paths.values():
            initialize(path, MATCHED_WIDTH_PROFILES)
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        database, manifest = root / "ledger.sqlite", root / "scopes.json"
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(piece for name in paths for piece in ("--versioned-execution-scope", name)))
        with providers(paths) as actual:
            cases = {name: declaration(name, transport[0], 0, MATCHED_WIDTH_PROFILES) for name, transport in actual.items()}
            for descriptor, _, _ in cases.values():
                descriptor.update(bind_policy_version=True, require_versioned_measurements=True, require_execution_receipts=True)
            manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
            with serve(root, options, database, viewer, executor, startup_timeout=180) as (process, read, write):
                ledger = Ledger(database)
                arms = {name: ExecutedStageTrial(read, write, actual[name], cases[name]) for name in paths}
                observations = {name: holdout(arm) for name, arm in arms.items()}
                stable = ledger.get("mcp")
                race = interrupt_measurement(arms["http"], paths["http"], ledger)
                fresh, restored = holdout(arms["http"])
                assert ledger.get("mcp") == stable
                assert all(arms["mcp"].predict(i) == expected for i, expected in observations["mcp"][1].items())
                retained = {"http": restored, "mcp": observations["mcp"][1]}
                process.kill()
                assert process.wait(timeout=20) < 0
        with providers(paths), serve(root, options, database, viewer, executor, startup_timeout=180) as (_, read, write):
            for name, arm in arms.items():
                arm.reads, arm.writes = read, write
                assert {index: arm.predict(index) for index in retained[name]} == retained[name]
        audited = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema", "--db", database, *common], timeout=180))
        assert audited == {name: arm.revision for name, arm in arms.items()}
        return {"run": 496, "releaseCommit": commit, "accepted": True, "initial": {name: case[0] for name, case in observations.items()},
                "afterSwitch": fresh, "race": race, "isolatedScopePreserved": True, "restartEqual": True, "audit": audited,
                "stageCalls": {name: arm.stage_calls for name, arm in arms.items()},
                "invalidBindingsRejected": {name: arm.bindings_checked for name, arm in arms.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.release_commit), indent=2, sort_keys=True))
