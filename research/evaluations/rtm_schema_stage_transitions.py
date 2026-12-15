"""Verify receipt-backed executed stage transitions in the deployed schema journal."""

import argparse
import json
import secrets
import subprocess
import sys
from contextlib import ExitStack, contextmanager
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
from rtm_versioned_executed_provenance import ExecutedStageTrial, flip_stage

from rtm_service.ledger import Ledger
from rtm_service.versioned_execution import (
    STAGE_MEASUREMENT,
    collect_versioned_measurement,
    recover_stage_transitions,
    recover_versioned,
    request_identity,
    stage_measurement_value,
)


@contextmanager
def providers(paths):
    with ExitStack() as stack:
        yield {name: stack.enter_context(factory(paths[name], evidence_scope=name, profile_routed=True,
                                                 stage_receipts=True, stage_transitions=True))
               for name, factory in (("http", openapi_provider), ("mcp", mcp_provider))}


def declare(name, transport):
    definition, rows, payloads = declaration(name, transport[0], 0, MATCHED_WIDTH_PROFILES)
    points = []
    for index, payload in enumerate(payloads):
        diagnostic = deepcopy(payload)
        batch = diagnostic["batch"] if transport[0][4] else diagnostic
        batch.update(bad=0, batch=1000 + index)
        points.append({"payload": diagnostic, "context": {}})
    definition["instrumentation"]["stage_diagnostics"] = {
        "points": points, "channels": {instrument: {"stage": instrument, "projection": "changed"}
                                       for instrument in transport[0][3]}}
    definition.update(bind_policy_version=True, require_versioned_measurements=True, require_execution_receipts=True)
    return definition, rows, payloads


class TransitionTrial(ExecutedStageTrial):
    def __init__(self, reader, writer, transport, case, ledger):
        self.diagnostics = case[0]["instrumentation"]["stage_diagnostics"]
        self.stage_packets = {}
        self.rejected_packets = {}
        self.ledger = ledger
        self.measurement_events = []
        super().__init__(reader, writer, transport, case)

    def read_stage(self, instrument, index, *, required_version=None):
        query = {**self.diagnostics["points"][index], "schema_sha256": self.schema.digest}
        version = required_version if required_version is not None else self.provider_snapshot(query)["policy_version"]
        key = version, index
        if key not in self.stage_packets:
            self.stage_calls += 1
            attempt = attempt_id(self.name, "stage-transition", self.stage_calls, version, index)
            executed = self.execute_stage(query, version, attempt)
            if executed.get("status") == "policy_changed":
                conflict = recover_versioned(attempt, version, lookup=lambda _: executed, query=query, evidence_scope=self.name)
                assert conflict["status"] == "policy_changed" and self.lookup(attempt) is None
                self.version_conflicts += 1
                return {"point": index, "policy_version": conflict["policy_version"], "status": "policy_changed"}
            stored = self.lookup(attempt)
            assert executed == stored and stored["executed_steps"] == list(self.channels)
            self.stage_packets[key] = recover_stage_transitions(attempt, version, index, lookup=lambda _: stored,
                                                                query=query, evidence_scope=self.name)
        return self.stage_packets[key]

    def check_admission(self, packet):
        readings = packet["stage_readings"]
        first, second = readings[:2]
        ordinary = [{"point": index, "policy_version": self.policy, "value": 0} for index in range(len(readings))]
        numeric = {key: value for key, value in packet.items() if key != "stage_readings"}
        mismatched_request = [{**second, "point": 0}, *readings[1:]]
        duplicate_attempt = [{**first, "receipt": {**first["receipt"], "attempt": second["receipt"]["attempt"]}}, *readings[1:]]
        other_scope = [{**first, "receipt": {**first["receipt"], "scope": "wrong-scope"}}, *readings[1:]]
        old_version = [{**first, "receipt": {**first["receipt"], "policy_version": "unrelated-version"}}, *readings[1:]]
        omitted_stage = [{**first, "executed_steps": [], "executed_transitions": []}, *readings[1:]]
        bad_chain = deepcopy(first)
        bad_chain["executed_transitions"][1][1] ^= 1
        tests = {"numericOnly": ({**numeric, "readings": ordinary}, (409, "stage_readings_required")),
                 "wrongRequest": ({**packet, "stage_readings": mismatched_request}, (409, "stage_receipt_conflict")),
                 "wrongScope": ({**packet, "stage_readings": other_scope}, (409, "stage_receipt_conflict")),
                 "otherPolicy": ({**packet, "stage_readings": old_version}, (409, "stage_receipt_conflict")),
                 "duplicateAttempt": ({**packet, "stage_readings": duplicate_attempt}, (409, "stage_receipt_conflict")),
                 "missingPoint": ({**packet, "stage_readings": readings[:-1]}, (409, "stage_receipt_conflict")),
                 "missingStage": ({**packet, "stage_readings": omitted_stage}, (409, "stage_receipt_conflict")),
                 "brokenChain": ({**packet, "stage_readings": [bad_chain, *readings[1:]]}, (422, "invalid_input"))}
        saved = self.ledger.get(self.name)
        for label, (data, expected) in tests.items():
            body = event(self.schema, f"invalid-{label}", self.revision, "measure", policy_version=self.policy, **data)
            status, response = self.request("POST", "events", body)
            assert (status, response["error"]) == expected, (label, status, response)
            self.rejected_packets[label] = status
        assert self.ledger.get(self.name) == saved

    def acquire(self, *, verify_stale=False):
        while plan := self.ticket("instrument-plan"):
            instrument = plan["instrument"]
            settings = self.diagnostics["channels"][instrument]
            assert plan["sample_format"] == STAGE_MEASUREMENT and plan["stage"] == settings
            ticket = {"revision": self.revision, "policy_version": self.policy, "plan": plan}
            packet = collect_versioned_measurement(ticket, read=self.read_stage)
            assert packet.pop("status") == "completed" and packet.pop("policy_version") == self.policy
            if not self.rejected_packets:
                self.check_admission(packet)
            recorded = self.record(f"stage-transitions-{self.revision}", "measure", **packet)
            status, replayed = self.request("POST", "events", recorded)
            assert status == 200 and replayed == {"revision": self.revision, "replayed": True}
            if verify_stale:
                response = self.request("POST", "events", {**recorded, "expected_revision": self.revision, "event_id": f"stale-{self.revision}"})
                assert response[0] == 409
            self.measurement_events.append(recorded)
            self.measured[instrument] = [stage_measurement_value(
                reading, point, self.policy, scope=self.name, settings=settings,
                request_sha256=request_identity(**self.diagnostics["points"][point]))
                for point, reading in enumerate(packet["stage_readings"])]


def held_trial(arm):
    arm.run_plan()
    unseen = [point for point, row in enumerate(arm.rows) if row["bad"] and point not in arm.touched]
    assert len(unseen) >= 12 and len(arm.probes) >= 2
    predicted = {point: arm.predict(point) for point in unseen}
    support = [point for point in sorted(arm.touched) if arm.rows[point]["bad"]]
    global_prob = mean(arm.actuals[point] for point in support)
    baseline = {}
    for point in unseen:
        local = [arm.actuals[prior] for prior in support if arm.rows[point]["profile"] == arm.rows[prior]["profile"]]
        baseline[point] = (sum(local) + global_prob) / (len(local) + 1)
    commitment = seal({"learned": predicted, "stageIdsAndProfile": baseline})
    assert all(item["status"] == "tentative" and item["instruments"] == sorted(arm.channels) for item in predicted.values())
    actual = {point: arm.execute_point(point) for point in unseen}
    assert all(int(predicted[point]["probability"] >= .5) == label for point, label in actual.items())
    learned_brier = mean((predicted[point]["probability"] - label)**2 for point, label in actual.items())
    baseline_brier = mean((baseline[point] - label)**2 for point, label in actual.items())
    assert baseline_brier - learned_brier >= .01

    last = arm.probes[-1]
    arm.record(f"reverse-{arm.revision}", "correct", target=last["event_id"], rejected=1 - last["rejected"])
    changed = sum(arm.predict(point).get("probability") != result["probability"] for point, result in predicted.items())
    assert changed > 0
    confirmed = arm.execute_point(last["point"])
    assert confirmed == last["rejected"]
    arm.record(f"restore-{arm.revision}", "correct", target=last["event_id"], rejected=confirmed)
    restored = {point: arm.predict(point) for point in unseen}
    assert restored == {point: {**result, "revision": arm.revision} for point, result in predicted.items()}
    return {"policyVersion": arm.policy, "held": len(unseen), "probes": len(arm.probes), "commitment": commitment,
            "changedOnCorrection": changed, "forecasts": predicted, "stageIdsAndProfile": baseline, "actual": actual,
            "learnedBrier": learned_brier, "stageIdsAndProfileBrier": baseline_brier}, restored


def race(arm, path):
    previous_receipt = arm.probes[-1]
    flip_stage(path)
    arm.activate_current_policy()
    stale = {**previous_receipt, "expected_revision": arm.revision, "event_id": f"stale-receipt-{arm.revision}"}
    assert arm.request("POST", "events", stale)[0] == 409 and arm.predict(0)["status"] == "abstained"
    arm.observe(6)
    arm.observe(30)
    plan = arm.ticket("instrument-plan")
    saved = arm.ledger.get(arm.name)
    reads = []

    def interrupted(instrument, index):
        if index == 1:
            flip_stage(path)
        result = arm.read_stage(instrument, index, required_version=arm.policy)
        reads.append(result)
        return result

    ticket = {"revision": arm.revision, "plan": plan, "policy_version": arm.policy}
    interrupted_result = collect_versioned_measurement(ticket, read=interrupted)
    assert interrupted_result == {"status": "policy_changed", "policy_version": "policy-3"} and len(reads) == 2
    mixed = [reads[0], *(arm.read_stage(plan["instrument"], i) for i in range(1, plan["point_count"]))]
    stale = event(arm.schema, "mixed-stage-transitions", arm.revision, "measure", instrument=plan["instrument"],
                  plan_sha256=plan["plan_sha256"], stage_readings=mixed, policy_version=arm.policy)
    answer = arm.request("POST", "events", stale)
    assert answer[0] == 409 and answer[1]["error"] == "stage_receipt_conflict" and arm.ledger.get(arm.name) == saved
    arm.activate_current_policy()
    stale.update(event_id="stale-stage-plan", expected_revision=arm.revision, policy_version=arm.policy)
    answer = arm.request("POST", "events", stale)
    assert answer[0] == 409 and answer[1]["error"] == "stale_measurement"
    return {"policyConflict": interrupted_result["policy_version"], "partialReadingsDiscarded": True, "oldPlanRejected": True,
            "mixedVersionsRejected": True, "conflictsWithoutExecution": arm.version_conflicts}


def run(checkpoint, weights, release):
    with TemporaryDirectory(prefix="rtm-dr-stage-transitions-") as directory:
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
            cases = {name: declare(name, transport) for name, transport in actual.items()}
            manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
            with serve(root, options, database, viewer, executor, startup_timeout=180) as (process, read, write):
                ledger = Ledger(database)
                arms = {name: TransitionTrial(read, write, actual[name], cases[name], ledger) for name in paths}
                cohorts = {name: held_trial(arm) for name, arm in arms.items()}
                stable = ledger.get("mcp")
                interrupted = race(arms["http"], paths["http"])
                fresh, retained = held_trial(arms["http"])
                assert ledger.get("mcp") == stable
                assert {point: arms["mcp"].predict(point) for point in cohorts["mcp"][1]} == cohorts["mcp"][1]
                process.kill()
                assert process.wait(timeout=20) < 0
        with providers(paths) as restarted, serve(root, options, database, viewer, executor, startup_timeout=180) as (_, read, write):
            for name, arm in arms.items():
                arm.reads, arm.writes = read, write
                saved = retained if name == "http" else cohorts[name][1]
                assert {point: arm.predict(point) for point in saved} == saved
                reading = arm.measurement_events[-1]["stage_readings"][0]
                attempt = reading["receipt"]["attempt"]
                assert restarted[name][3](attempt) == {key: value for key, value in reading.items() if key != "point"}
                events = [row["event"] for row in ledger.history(name, 0, 200) if row["event"]["type"] == "measure"]
                assert events == arm.measurement_events
        audited = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema", "--db", database, *common], timeout=180))
        assert audited == {name: arm.revision for name, arm in arms.items()}
        return {"run": 500, "releaseCommit": release, "accepted": True, "cohorts": {name: record[0] for name, record in cohorts.items()},
                "afterSwitch": fresh, "race": interrupted, "restartEqual": True, "isolatedScopePreserved": True, "audit": audited,
                "rejectedPackets": {name: arm.rejected_packets for name, arm in arms.items()},
                "acceptedMeasurementEvents": {name: len(arm.measurement_events) for name, arm in arms.items()},
                "stageCalls": {name: arm.stage_calls for name, arm in arms.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.release_commit), indent=2, sort_keys=True))
