"""Learn a signed execution-context boundary and compare a fixed probe order."""

import argparse
import json
import subprocess
import sys
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory

import rtm_grouped_memory_training as grouped
import rtm_schema_joint_readout as supplier
from rtm_joint_request_condition import decide, replay
from rtm_matched_route_revalidation import persistent_http_tool
from rtm_schema_conditional_forecast import intervene, withdraw_and_restore
from rtm_schema_joint_rollover import AdaptiveTrial
from rtm_schema_release import event, serve

from rtm_model.request_condition import Candidate, candidate_partitions, outcomes

TRIALS = {"http": (188, 5, 6), "mcp": (8, 3, 1)}


class ContextTrial(AdaptiveTrial):
    def __init__(self, read, write, transport, case):
        self.contexts = tuple(point["context"] for point in case[0]["points"])
        super().__init__(read, write, transport, case)

    def query(self, index):
        return {**super().query(index), "context": self.contexts[index]}


def fixed_order(arm, profiles, initial, budget):
    fields = {}
    for point in profiles:
        observed = arm.schema.measure(arm.payloads[point], context=arm.contexts[point])
        fields[point] = {field: value for field, value in observed.items()
                         if field[:2] in (("value", "request"), ("value", "context"))}
    choices = (Candidate(None, None, dict.fromkeys(profiles, 0)), *candidate_partitions(fields))

    def observe(point):
        assert point not in initial
        outcome = arm.execute_point(point)
        receipt = arm.receipts.pop(point)
        assert receipt["status"] == "completed" and receipt["outcome"] == outcome
        return receipt

    return replay(choices, profiles, initial, observe, budget=budget)


def compare_trials(arm, role, cut):
    active = {point for point, row in enumerate(arm.rows) if row["bad"]}
    for point in sorted(active):
        if arm.rows[point]["batch"] == 0:
            arm.observe(point)
    arm.acquire()
    initial = {point: arm.actuals[point] for point in sorted(arm.touched)}
    assert len(initial) == 8 and all(reply["status"] == "abstained" for reply in supplier.read_all(arm, active).values())
    probes = intervene(arm)
    assert probes
    names = sorted(arm.measured, reverse=True)
    profiles = {point: sum(arm.measured[name][point] << bit for bit, name in enumerate(names))
                for point in active}
    fixed, state = fixed_order(arm, profiles, initial, len(probes))
    assert len(fixed) == len(probes)
    held = sorted(active - arm.touched - {row["point"] for row in fixed})
    counts = [sum((arm.rows[point]["batch"] < cut) == lower for point in held) for lower in (True, False)]
    assert len(held) >= 12 and min(counts) >= 4
    forecasts = supplier.read_all(arm, held)
    fixed_predictions = {point: decide(outcomes(state, profiles[point], point)) for point in held}
    fingerprint = sha256(supplier.canonical([forecasts, fixed_predictions]).encode()).hexdigest()
    actuals = {point: arm.execute_point(point) for point in held}
    assert fingerprint == sha256(supplier.canonical([forecasts, fixed_predictions]).encode()).hexdigest()
    expected = {"path": list(supplier.CONTEXT_PATHS[role]), "operator": "<", "threshold": cut, "location": "context"}
    assert all(reply["status"] == "tentative" and reply["request_condition"] == expected for reply in forecasts.values())
    delta = max(abs(reply["probability"] - actuals[point]) for point, reply in forecasts.items())
    assert delta <= .002
    fixed_correct = sum(value == actuals[point] for point, value in fixed_predictions.items())
    return {"initial": initial, "probes": probes, "fixedProbes": fixed, "heldBelowAndAbove": counts,
            "forecasts": forecasts, "fixedPredictions": fixed_predictions, "actuals": actuals,
            "forecastDigest": fingerprint, "maximumDirectDelta": delta, "adaptiveCorrect": len(held),
            "fixedCorrect": fixed_correct, "fixedAbstained": sum(value is None for value in fixed_predictions.values())}


def verify_receipt_binding(arm, result):
    original = next(iter(result["forecasts"]))
    replacement = next(point for point in range(len(arm.rows)) if arm.payloads[point] == arm.payloads[original]
                       and arm.contexts[point] != arm.contexts[original])
    receipt = arm.receipts[original]
    response = arm.conditional(arm.query(replacement), arm.policy, receipt["attempt"])
    assert response == {"status": "attempt_conflict"}
    invalid = event(arm.schema, receipt["attempt"], arm.revision, "observe", point=replacement,
                    rejected=receipt["outcome"], receipt=receipt, policy_version=arm.policy)
    status, body = arm.request("POST", "events", invalid)
    assert status == 409 and body["error"] == "execution_receipt_conflict", (status, body)
    return {"receipt": receipt, "original": arm.query(original), "altered": arm.query(replacement),
            "providerRejected": True, "journalRejected": True}


def run(checkpoint, weights, release, *, contrast_first=False):
    with TemporaryDirectory(prefix="rtm-context-condition-") as folder, ExitStack() as resources:
        root = Path(folder)
        cases, adapters, signatures = {}, {}, {}
        for role, (mask, cut, variant) in TRIALS.items():
            path = root / f"{role}.sqlite"
            supplier.initialize_provider(path, mask=mask)
            if role == "http":
                tool = resources.enter_context(persistent_http_tool(
                    publication=supplier.PROTOCOL_API, endpoint=supplier.ENDPOINT,
                    provider=partial(supplier.provider, path, role, cube=True, request_condition=(cut, variant), context_condition=True)))
            else:
                tool = resources.enter_context(grouped.mcp_tool(supplier.__file__, structured=True,
                    arguments=(str(path), "--cube", "--request-condition", str(cut), str(variant), "--context-condition")))
            cases[role], schema = supplier.declaration(role, cube=True, replicas=8, context_condition=True)
            cases[role][0].update(adaptive_joint_probes=True, require_complete_joint_grid=True,
                                  three_role_joint_readout=True, discover_request_condition=True)
            if contrast_first:
                cases[role][0]["prioritize_condition_contrasts"] = True
            adapters[role], signatures[role] = supplier.provider_adapter(role, schema, tool, cube=True)

        viewer, executor = token_hex(24), token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        manifest, ledger = root / "scopes.json", root / "ledger.sqlite"
        manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(part for scope in supplier.SCOPES.values() for part in ("--versioned-execution-scope", scope)))
        with serve(root, options, ledger, viewer, executor, startup_timeout=280) as (process, read, write):
            arms = {role: ContextTrial(read, write, adapters[role], cases[role]) for role in TRIALS}
            results = {role: compare_trials(arms[role], role, cut) for role, (_, cut, _) in TRIALS.items()}
            stable = {role: result["forecasts"] for role, result in results.items()}
            for role, (_, cut, variant) in TRIALS.items():
                peer = next(name for name in TRIALS if name != role)
                results[role]["receiptBinding"] = verify_receipt_binding(arms[role], results[role])
                proof = withdraw_and_restore(arms[role], arms[peer], results[role], stable[peer], role, cut, variant)
                results[role]["correction"] = proof
                stable[role] = proof["forecasts"]
            supplier.stop(process)
        with serve(root, options, ledger, viewer, executor, startup_timeout=280) as (_, read, write):
            for role, arm in arms.items():
                arm.reads, arm.writes = read, write
                assert supplier.read_all(arm, stable[role]) == stable[role]
        audit = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema",
                                                   "--db", ledger, *common], timeout=600))
        assert audit == {arm.name: arm.revision for arm in arms.values()}
        return {"run": 645 if contrast_first else 643, "release": release, "suppliers": results, "auditedRevisions": audit,
                "verifiedSignatures": {role: len(ids) for role, ids in signatures.items()}, "restoredAfterRestart": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--contrast-first", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.release, contrast_first=args.contrast_first), indent=2, sort_keys=True))
