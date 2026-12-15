"""Verify the R543 selective diagnostic through the product journal and both providers."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from rtm_adaptive_signed_route import AdaptiveTrial
from rtm_current_route_control import SELECTIVE, controls, key
from rtm_route_recency_preflight import POWER
from rtm_schema_dual_instruments import MATCHED_WIDTH_PROFILES
from rtm_schema_versioned_execution import SELECTIVE_HISTORY, selective_fixture_bits, stage_signer_for
from rtm_signed_route_transfer import projection, span
from rtm_signed_stage_evidence import run_mode

from rtm_service.adaptive_measurement import collect_adaptive_measurement, next_challenge
from rtm_service.versioned_execution import ToolProtocolError, stage_signature_payload


@cache
def decisions():
    tables, _ = controls(SELECTIVE)
    return tables["selective"]


class SelectiveTrial(AdaptiveTrial):
    fixture_mode = "selective"

    @staticmethod
    def configure(definition):
        AdaptiveTrial.configure(definition)
        diagnostics = definition["instrumentation"]["stage_diagnostics"]
        route = diagnostics["adaptive_route"]
        del route["current"]
        channel = next(iter(diagnostics["channels"]))
        route["selective"] = {"history": [projection(name) for name in SELECTIVE_HISTORY],
                              "repeat": projection("repeat-probe"), "control": projection("positive-control"),
                              "channel": channel,
                              "route_when": [list(row) for row, posterior in sorted(decisions().items())
                                             if posterior > POWER]}

    def expected_action(self, point):
        history, proof = selective_fixture_bits(point)
        first = MATCHED_WIDTH_PROFILES.index(self.rows[point]["profile"]) % 2
        posterior = decisions()[key(history, proof, first)]
        return f"lane-{point % 4}" if posterior > POWER else "common"

    def check_routes(self, plan, packet):
        pair, *rest = packet["adaptive_readings"]
        witness, challenge = pair["witness"], pair["challenge"]
        spec, root, public = plan["adaptive_route"], plan["plan_sha256"], plan["signing_public_key"]
        action, _, binding = next_challenge(spec, root, witness, 0, self.policy, self.name, public)
        wrong_action = "lane-0" if action == "common" else "common"
        wrong_challenge = self.read_route(wrong_action, 0, binding, counts=False)
        self.reject_measurement("signedWrongChallenge", {**packet, "adaptive_readings": [
            {"witness": witness, "challenge": wrong_challenge}, *rest]})
        signer = stage_signer_for(self.ledger.path.parent / f"{self.name}.key")

        def signed(reading):
            return {**reading, "signature": signer.sign(stage_signature_payload(reading, root)).hex()}

        stages = [(step, after) for step, _, after in witness["executed_transitions"]]
        last, result = stages[-1]
        wrong_role = "repeat-probe" if last == "positive-control" else "positive-control"
        wrong_branch = [*stages[:-1], (wrong_role, result)]
        unordered = [*stages[:2], stages[3], stages[2], *stages[4:]]
        modified = deepcopy(witness)
        modified["executed_transitions"][0][1] ^= 1
        other_scope = signed({**witness, "receipt": {**witness["receipt"], "scope": "unapproved"}})
        old_policy = signed({**witness, "receipt": {**witness["receipt"], "policy_version": "outdated"}})
        cases = {"changedSignedHistory": modified, "signedWrongScope": other_scope, "signedOldPolicy": old_policy}
        for label, steps in (("signedWrongProbe", wrong_branch), ("signedWrongOrder", unordered)):
            cases[label] = signed({**witness, "executed_steps": [stage for stage, _ in steps],
                                   "executed_transitions": span(steps)})
        ticket = {"revision": self.revision, "policy_version": self.policy, "plan": plan}
        for name, reading in cases.items():
            actions = []

            def read(action, point, binding):
                actions.append((action, point))
                return reading

            try:
                collect_adaptive_measurement(ticket, scope=self.name, read=read)
            except ToolProtocolError:
                assert actions == [("witness", 0)]
            else:
                raise AssertionError(f"Client accepted {name}.")
            self.reject_measurement(name, {**packet, "adaptive_readings": [
                {"witness": reading, "challenge": challenge}, *rest]})

    def acquire(self, *, verify_stale=False):
        before = len(self.measurement_events)
        super().acquire(verify_stale=verify_stale)
        if len(self.measurement_events) == before:
            return
        phases = Counter(pair["witness"]["executed_steps"][-1]
                         for pair in self.measurement_events[-1]["adaptive_readings"])
        assert phases == {"repeat-probe": 24, "positive-control": 24}
        for column, name in enumerate(self.channels):
            expected = [MATCHED_WIDTH_PROFILES.index(row["profile"]) >> column & 1 for row in self.rows]
            assert self.measured[name] == expected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--release", required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="rtm-selective-release-") as folder:
        arms, audited = run_mode(Path(folder) / "selective", args.checkpoint.resolve(), args.weights.resolve(),
                                 signed=True, adaptive_trial=SelectiveTrial, verify_backup=True)
    for report in arms.values():
        assert report["challengeCounts"]["common"] > 0
        assert sum(count for name, count in report["challengeCounts"].items() if name != "common") > 0
    print(json.dumps({"run": 544, "release": args.release, "productAudit": audited, "transports": arms},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
