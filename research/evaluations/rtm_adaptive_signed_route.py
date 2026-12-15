"""Exercise adaptive diagnostic selection in the signed product journal."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from rtm_schema_release import event
from rtm_schema_versioned_execution import attempt_id
from rtm_signed_stage_evidence import SignedTrial, run_mode
from rtm_versioned_executed_provenance import flip_stage

from rtm_service.adaptive_measurement import ROUTE_CHALLENGES, collect_adaptive_measurement, next_challenge, resolve_challenge
from rtm_service.versioned_execution import (
    recover_stage_transitions, recover_versioned, request_identity, stage_measurement_value,
)

RUN = 533


def expected_action(point):
    return f"lane-{point % 4}" if point // 4 % 4 == 0 else "common"


class AdaptiveTrial(SignedTrial):
    def expected_action(self, point):
        return expected_action(point)

    @staticmethod
    def configure(definition):
        diagnostics = definition["instrumentation"]["stage_diagnostics"]
        choices = []
        for index, first in enumerate(diagnostics["points"]):
            row = []
            for branch in range(len(ROUTE_CHALLENGES)):
                point = deepcopy(first)
                payload = point["payload"]
                fields = payload["batch"] if isinstance(payload.get("batch"), dict) else payload
                fields["batch"] = 2000 + 256 * branch + index
                row.append(point)
            choices.append(row)
        diagnostics["adaptive_route"] = {
            "route_bits": [{"stage": name, "projection": "after"} for name in ("route-high", "route-low")],
            "current": {"stage": "diagnostic-current", "projection": "after"},
            "witness": {"stage": "route-confirmed", "projection": "after"},
            "challenge_points": choices,
        }

    def __init__(self, *args):
        self.challenge_counts = Counter()
        super().__init__(*args)

    def read_route(self, action, index, binding, *, counts=True):
        if counts:
            self.stage_calls += 1
        if action == "witness":
            point = self.diagnostics["points"][index]
        else:
            point = self.diagnostics["adaptive_route"]["challenge_points"][index][ROUTE_CHALLENGES.index(action)]
        attempt = attempt_id(self.name, "adaptive-stage", self.stage_calls, self.policy, index, action, binding)
        query = {**point, "schema_sha256": self.schema.digest}
        result = self.execute_stage(query, self.policy, attempt, plan_sha256=binding)
        if result.get("status") == "policy_changed":
            confirmed = recover_versioned(attempt, self.policy, lookup=lambda _: result, query=query, evidence_scope=self.name)
            return {"status": "policy_changed", "point": index, "policy_version": confirmed["policy_version"]}
        return recover_stage_transitions(attempt, self.policy, index, lookup=lambda _: result, query=query, evidence_scope=self.name)

    def check_routes(self, plan, packet):
        pair, *rest = packet["adaptive_readings"]
        first = pair["witness"]
        spec, root, key = plan["adaptive_route"], plan["plan_sha256"], plan["signing_public_key"]
        action, _, digest = next_challenge(spec, root, first, 0, self.policy, self.name, key)
        assert action == "lane-0"
        wrong = self.read_route("lane-1", 0, digest, counts=False)
        assert wrong["executed_transitions"] != pair["challenge"]["executed_transitions"]
        forged = deepcopy(first)
        forged["executed_transitions"][0][1] ^= 1
        changed_chain = {"witness": forged, "challenge": pair["challenge"]}
        swapped = {"witness": first, "challenge": {**rest[0]["challenge"], "point": 0}}
        for name, replacement in (("signedWrongBranch", {"witness": first, "challenge": wrong}),
                                  ("modifiedWitness", changed_chain), ("mixedChallenge", swapped)):
            self.reject_measurement(name, {**packet, "adaptive_readings": [replacement, *rest]})
        self.reject_measurement("incompleteGrid", {**packet, "adaptive_readings": [pair, *rest[:-1]]})
        state = self.ledger.get(self.name)
        raw = {**packet, "adaptive_readings": [{"witness": first}, *rest]}
        body = event(self.schema, "firstOnly", self.revision, "measure", policy_version=self.policy, **raw)
        status, reply = self.request("POST", "events", body)
        assert (status, reply["error"]) == (422, "invalid_input") and self.ledger.get(self.name) == state
        self.rejected_packets["firstOnly"] = status

    def acquire(self, *, verify_stale=False):
        plan = self.ticket("instrument-plan")
        if plan is None:
            return
        assert plan["stage_signature_required"] is True
        ticket = {"revision": self.revision, "policy_version": self.policy, "plan": plan}

        def read(action, point, binding):
            if action != "witness":
                assert action == self.expected_action(point)
                self.challenge_counts[action] += 1
            return self.read_route(action, point, binding)

        packet = collect_adaptive_measurement(ticket, scope=self.name, read=read)
        assert packet.pop("status") == "completed" and packet.pop("policy_version") == self.policy
        if not self.rejected_packets:
            self.check_routes(plan, packet)
        recorded = self.record_atomically(packet, plan["stage_group"])
        self.measurement_events.append(recorded)
        assert self.request("POST", "events", recorded) == (200, {"revision": self.revision, "replayed": True})
        if verify_stale:
            stale = {**recorded, "event_id": f"stale-{self.revision}", "expected_revision": self.revision}
            assert self.request("POST", "events", stale)[0] == 409
        self.measured = {name: [] for name in plan["stage_group"]}
        for point, pair in enumerate(packet["adaptive_readings"]):
            action, identity, _, early = resolve_challenge(plan["adaptive_route"], plan["plan_sha256"], pair["witness"],
                                                           point, self.policy, self.name, plan["signing_public_key"])
            approved = self.diagnostics["adaptive_route"]["challenge_points"][point][ROUTE_CHALLENGES.index(action)]
            assert action == self.expected_action(point) and identity == request_identity(**approved)
            for name, settings in plan["stage_group"].items():
                result = early[1] if early is not None and name == early[0] else stage_measurement_value(
                    pair["challenge"], point, self.policy, scope=self.name, settings=settings, request_sha256=identity)
                self.measured[name].append(result)
        assert self.ledger.get(self.name)[1]["measured"] == self.measured
        assert self.ticket("instrument-plan") is None

    def reject_retired_readings(self):
        plan = self.ticket("instrument-plan")
        old = self.measurement_events[0]
        assert plan["plan_sha256"] != old["plan_sha256"]
        self.reject_measurement("retiredPlanSignature", {"plan_sha256": plan["plan_sha256"], "instrument": plan["instrument"],
                                                        "adaptive_readings": old["adaptive_readings"]})

    def check_policy_race(self, path):
        old = self.measurement_events[-1]
        self.record("race-withdraw", "unmeasure", instrument=old["instrument"])
        self.measured.clear()
        plan = self.ticket("instrument-plan")
        ticket = {"revision": self.revision, "policy_version": self.policy, "plan": plan}
        saved, actions = self.ledger.get(self.name), []

        def read(action, point, binding):
            result = self.read_route(action, point, binding)
            actions.append(action)
            if action == "witness":
                flip_stage(path)
            return result

        conflict = collect_adaptive_measurement(ticket, scope=self.name, read=read)
        assert actions == ["witness", self.expected_action(0)]
        assert conflict == {"status": "policy_changed", "policy_version": "policy-2"}
        assert self.ledger.get(self.name) == saved
        self.activate_current_policy()
        stale = {**old, "event_id": "repeat-obsolete-policy", "expected_revision": self.revision}
        assert self.request("POST", "events", stale)[0] == 409
        assert self.predict(0)["status"] == "abstained"
        return {**conflict, "actions": actions, "discarded": True}


def run(checkpoint, weights, release):
    with TemporaryDirectory(prefix="rtm-adaptive-signed-") as folder:
        root = Path(folder)
        baseline, baseline_audit = run_mode(root / "baseline", checkpoint, weights, signed=True)
        adaptive, adaptive_audit = run_mode(root / "adaptive", checkpoint, weights, signed=True, adaptive_trial=AdaptiveTrial)
    for name, control in baseline.items():
        candidate = adaptive[name]
        for key in ("held", "measured", "outcomes", "predictions", "coverage", "brier"):
            assert control[key] == candidate[key], (name, key)
        assert candidate["diagnosticCalls"] == 2 * control["diagnosticCalls"]
        assert candidate["challengeCounts"] == {"common": 72, "lane-0": 6, "lane-1": 6, "lane-2": 6, "lane-3": 6}
    return {"run": RUN, "releaseCommit": release, "accepted": True, "baseline": baseline, "adaptive": adaptive,
            "baselineAudit": baseline_audit, "adaptiveAudit": adaptive_audit}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint.resolve(), args.weights.resolve(), args.release), indent=2, sort_keys=True))
