"""Exercise atomic receipt-backed measurement through the deployed journal."""

import argparse
import json
import secrets
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from rtm_schema_dual_instruments import MATCHED_WIDTH_PROFILES
from rtm_schema_release import serve
from rtm_schema_stage_transitions import (
    TransitionTrial,
    declare,
    held_trial,
    providers,
    race,
)
from rtm_schema_versioned_execution import initialize

from rtm_service.ledger import Ledger
from rtm_service.versioned_execution import (
    collect_versioned_measurement,
    request_identity,
    stage_measurement_value,
)


class AtomicTrial(TransitionTrial):
    def __init__(self, *args):
        self.concurrent_samples = []
        super().__init__(*args)

    def record_atomically(self, packet, group):
        ready, finished = Event(), Event()

        def monitor():
            samples = []
            while not finished.is_set():
                revision, state = self.ledger.get(self.name)
                samples.append((revision, sorted(state["measured"])))
                if len(samples) >= 12:
                    ready.set()
                finished.wait(.001)
            for _ in range(12):
                revision, state = self.ledger.get(self.name)
                samples.append((revision, sorted(state["measured"])))
            return samples

        before = self.revision
        with ThreadPoolExecutor(max_workers=1) as pool:
            reader = pool.submit(monitor)
            try:
                assert ready.wait(10)
                event = self.record(f"atomic-stages-{before}", "measure", **packet)
            finally:
                finished.set()
            samples = reader.result(timeout=10)
        candidates = {before: [], before + 1: sorted(group)}
        assert all(candidates[revision] == names for revision, names in samples)
        assert {revision for revision, _ in samples} == set(candidates)
        self.concurrent_samples.append({"before": before, "after": before + 1, "reads": len(samples)})
        return event

    def acquire(self, *, verify_stale=False):
        plan = self.ticket("instrument-plan")
        if plan is None:
            return
        group = plan["stage_group"]
        assert group == self.diagnostics["channels"] and len(group) == 2
        ticket = {"revision": self.revision, "policy_version": self.policy, "plan": plan}
        packet = collect_versioned_measurement(ticket, read=self.read_stage)
        assert packet.pop("status") == "completed" and packet.pop("policy_version") == self.policy
        if not self.rejected_packets:
            self.check_admission(packet)
            chosen = plan["stage"]["stage"]
            reading, *rest = packet["stage_readings"]
            without_other = {**reading, "executed_steps": [chosen],
                             "executed_transitions": [item for item in reading["executed_transitions"] if item[0] == chosen]}
            body = {"event_id": "missing-other-channel", "type": "measure", "expected_revision": self.revision,
                    "schema_sha256": self.schema.digest, "source": "atomic-diagnostic-check", "policy_version": self.policy,
                    **packet, "stage_readings": [without_other, *rest]}
            before = self.ledger.get(self.name)
            code, response = self.request("POST", "events", body)
            assert (code, response["error"]) == (409, "stage_receipt_conflict")
            explicit_channel = {**body, **packet, "event_id": "client-stage-projection", "stage_group": {packet["instrument"]: plan["stage"]}}
            assert self.request("POST", "events", explicit_channel)[0] == 422
            assert self.ledger.get(self.name) == before
            self.rejected_packets.update(missingOtherChannel=code, clientStageProjection=422)
        recorded = self.record_atomically(packet, group)
        self.measurement_events.append(recorded)
        assert self.request("POST", "events", recorded) == (200, {"revision": self.revision, "replayed": True})
        if verify_stale:
            stale = {**recorded, "event_id": f"stale-{self.revision}", "expected_revision": self.revision}
            assert self.request("POST", "events", stale)[0] == 409
        for instrument, settings in group.items():
            self.measured[instrument] = [stage_measurement_value(
                reading, point, self.policy, scope=self.name, settings=settings,
                request_sha256=request_identity(**self.diagnostics["points"][point]))
                for point, reading in enumerate(packet["stage_readings"])]
        assert self.ledger.get(self.name)[1]["measured"] == self.measured
        assert self.ticket("instrument-plan") is None


def without_revision(predictions):
    return {point: {key: value for key, value in row.items() if key != "revision"} for point, row in predictions.items()}


def withdraw(arm, points):
    original = arm.measurement_events[0]
    arm.record("withdraw-diagnostic", "unmeasure", instrument=original["instrument"])
    arm.measured.clear()
    saved = arm.ledger.get(arm.name)
    assert saved[1]["measured"] == {}
    assert arm.request("POST", "events", original)[0] == 200
    stale = {**original, "expected_revision": arm.revision, "event_id": "expired-withdrawn-plan"}
    assert arm.request("POST", "events", stale)[0] == 409
    assert all(arm.predict(point)["status"] == "abstained" for point in points)
    assert arm.ledger.get(arm.name) == saved
    return saved


def recover(arm, transport, predictions, saved, *, reads_per_point=1):
    assert arm.ledger.get(arm.name) == saved
    assert all(arm.predict(point)["status"] == "abstained" for point in predictions)
    arm.provider_snapshot = transport[1]
    arm.conditional = transport[2]
    arm.lookup, arm.execute_stage = transport[3:5]
    arm.stage_packets.clear()
    prior_calls = arm.stage_calls
    arm.acquire(verify_stale=True)
    def attempts(event):
        if "adaptive_readings" in event:
            return {reading["receipt"]["attempt"] for pair in event["adaptive_readings"] for reading in pair.values()}
        return {reading["receipt"]["attempt"] for reading in event["stage_readings"]}

    old, new = map(attempts, arm.measurement_events)
    assert not old & new and arm.stage_calls - prior_calls == reads_per_point * len(arm.rows)
    assert without_revision({point: arm.predict(point) for point in predictions}) == without_revision(predictions)
    return {"newDiagnostics": len(new), "restoredHeldPredictions": len(predictions), "revision": arm.revision}


def run_mode(root, checkpoint, weights, *, atomic):
    root.mkdir()
    paths = {name: root / f"{name}.sqlite" for name in ("http", "mcp")}
    for path in paths.values():
        initialize(path, MATCHED_WIDTH_PROFILES)
    viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
    (root / "viewer").write_text(viewer)
    (root / "executor").write_text(executor)
    database, manifest = root / "ledger.sqlite", root / "scopes.json"
    common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
    options = (*common, *(arg for name in paths for arg in ("--versioned-execution-scope", name)))
    with providers(paths) as transports:
        cases = {name: declare(name, transport) for name, transport in transports.items()}
        if atomic:
            for definition, _, _ in cases.values():
                definition["instrumentation"]["stage_diagnostics"]["atomic"] = True
        manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
        with serve(root, options, database, viewer, executor, startup_timeout=180) as (process, read, write):
            ledger = Ledger(database)
            trial = AtomicTrial if atomic else TransitionTrial
            arms = {name: trial(read, write, transport, cases[name], ledger) for name, transport in transports.items()}
            held = {name: held_trial(arm) for name, arm in arms.items()}
            reports = {
                name: {"held": held[name][0], "measured": arm.measured.copy(), "diagnosticCalls": arm.stage_calls,
                       "measureEvents": len(arm.measurement_events), "rejectedPackets": arm.rejected_packets}
                for name, arm in arms.items()
            }
            if atomic:
                for name, arm in arms.items():
                    assert len(arm.measurement_events) == 1 and arm.stage_calls == len(arm.rows)
                    sibling = "mcp" if name == "http" else "http"
                    saved_sibling = ledger.get(sibling)
                    reports[name]["withdrawn"] = withdraw(arm, held[name][1])
                    assert ledger.get(sibling) == saved_sibling
                process.kill()
                assert process.wait(timeout=20) < 0
    if atomic:
        with providers(paths) as restarted, serve(root, options, database, viewer, executor, startup_timeout=180) as (_, read, write):
            for name, arm in arms.items():
                arm.reads, arm.writes = read, write
                report = reports[name]
                report["recovery"] = recover(arm, restarted[name], held[name][1], report.pop("withdrawn"))
                report["concurrentSamples"] = arm.concurrent_samples
            stable = ledger.get("mcp")
            reports["http"]["policyRace"] = race(arms["http"], paths["http"])
            assert ledger.get("mcp") == stable
            assert without_revision({point: arms["mcp"].predict(point) for point in held["mcp"][1]}) == without_revision(held["mcp"][1])
    audited = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema", "--db", database, *common], timeout=180))
    assert audited == {name: arm.revision for name, arm in arms.items()}
    return reports, audited


def run(checkpoint, weights, commit):
    with TemporaryDirectory(prefix="rtm-atomic-stage-evidence-") as directory:
        baseline, baseline_audit = run_mode(Path(directory) / "baseline", checkpoint, weights, atomic=False)
        candidate, candidate_audit = run_mode(Path(directory) / "atomic", checkpoint, weights, atomic=True)
    for name, before in baseline.items():
        after = candidate[name]
        assert before["measured"] == after["measured"]
        assert before["held"]["actual"] == after["held"]["actual"]
        assert without_revision(before["held"]["forecasts"]) == without_revision(after["held"]["forecasts"])
        assert before["measureEvents"] == 2 and after["measureEvents"] == 1
        assert before["diagnosticCalls"] == after["diagnosticCalls"]
    return {"run": 519, "releaseCommit": commit, "accepted": True, "baseline": baseline, "candidate": candidate,
            "baselineAudit": baseline_audit, "candidateAudit": candidate_audit}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint.resolve(), args.weights.resolve(), args.release_commit), indent=2, sort_keys=True))
