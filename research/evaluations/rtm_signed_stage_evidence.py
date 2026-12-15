"""Run signed stage diagnostics through the actual schema service and two providers."""

import argparse
import json
import os
import secrets
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from rtm_atomic_stage_evidence import AtomicTrial, recover, withdraw
from rtm_durable_learned_comparison import held_trial, same_predictions, verify_guards
from rtm_schema_dual_instruments import MATCHED_WIDTH_PROFILES
from rtm_schema_release import event, serve
from rtm_schema_stage_transitions import declare
from rtm_schema_versioned_execution import initialize, mcp_provider, openapi_provider
from rtm_service.ledger import Ledger
from rtm_service.versioned_execution import stage_signature_payload

RUN = 531


@contextmanager
def providers(paths, keys, *, adaptive=False):
    with ExitStack() as stack:
        yield {name: stack.enter_context(factory(paths[name], evidence_scope=name, profile_routed=True,
                                                 stage_receipts=True, stage_transitions=True, stage_signing_key=keys.get(name),
                                                 adaptive_stage=adaptive))
               for name, factory in (("http", openapi_provider), ("mcp", mcp_provider))}


class SignedTrial(AtomicTrial):
    def acquire(self, *, verify_stale=False):
        plan = self.ticket("instrument-plan")
        if plan is None:
            return
        assert plan["stage_signature_required"] is True
        provider = self.execute_stage
        self.execute_stage = partial(provider, plan_sha256=plan["plan_sha256"])
        try:
            super().acquire(verify_stale=verify_stale)
        finally:
            self.execute_stage = provider

    def reject_measurement(self, name, packet):
        saved = self.ledger.get(self.name)
        body = event(self.schema, name, self.revision, "measure", policy_version=self.policy, **packet)
        status, response = self.request("POST", "events", body)
        assert (status, response["error"]) == (409, "stage_receipt_conflict"), (status, response)
        assert self.ledger.get(self.name) == saved
        self.rejected_packets[name] = status

    def check_admission(self, packet):
        super().check_admission(packet)
        first, *remaining = packet["stage_readings"]
        unsigned = {key: value for key, value in first.items() if key != "signature"}
        forged = deepcopy(first)
        forged["executed_transitions"][0][1] ^= 1  # Preserve the inter-stage chain.
        wrong_signer = Ed25519PrivateKey.generate()
        foreign = {**first, "signature": wrong_signer.sign(stage_signature_payload(first, packet["plan_sha256"])).hex()}
        for name, evidence in (("signatureMissing", unsigned), ("signedStateChanged", forged), ("wrongProviderKey", foreign)):
            self.reject_measurement(name, {**packet, "stage_readings": [evidence, *remaining]})

    def reject_retired_readings(self):
        plan = self.ticket("instrument-plan")
        old = self.measurement_events[0]
        assert plan["plan_sha256"] != old["plan_sha256"]
        self.reject_measurement("retiredPlanSignature", {"plan_sha256": plan["plan_sha256"],
                                                        "instrument": plan["instrument"],
                                                        "stage_readings": old["stage_readings"]})


def signing_keys(root, enabled):
    paths, public = {}, {}
    if enabled:
        for name in ("http", "mcp"):
            signer = Ed25519PrivateKey.generate()
            paths[name] = root / f"{name}.key"
            with os.fdopen(os.open(paths[name], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
                stream.write(signer.private_bytes_raw())
            public[name] = signer.public_key().public_bytes_raw().hex()
    return paths, public


def run_mode(root, checkpoint, weights, *, signed, adaptive_trial=None, verify_backup=False, axis_weights=None):
    adaptive = adaptive_trial is not None
    provider_mode = getattr(adaptive_trial, "fixture_mode", adaptive)
    reads_per_point = 2 if adaptive else 1
    root.mkdir()
    paths = {name: root / f"{name}.sqlite" for name in ("http", "mcp")}
    for path in paths.values():
        initialize(path, MATCHED_WIDTH_PROFILES)
    keys, public = signing_keys(root, signed)
    viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
    (root / "viewer").write_text(viewer)
    (root / "executor").write_text(executor)
    database, manifest = root / "ledger.sqlite", root / "scopes.json"
    common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights),
              "--schema-manifest", str(manifest))
    axis_digest = None
    if axis_weights is not None:
        common = (*common, "--axis-memory-weights", str(axis_weights))
        axis_digest = sha256(axis_weights.read_bytes()).hexdigest()
    options = (*common, *(arg for name in paths for arg in ("--versioned-execution-scope", name)))
    with providers(paths, keys, adaptive=provider_mode) as transports:
        cases = {name: declare(name, transport) for name, transport in transports.items()}
        for name, (definition, _, _) in cases.items():
            definition["learned_memory_comparison"] = True
            if axis_digest is not None:
                definition["learned_axis_memory_sha256"] = axis_digest
            diagnostics = definition["instrumentation"]["stage_diagnostics"]
            diagnostics["atomic"] = True
            if signed:
                diagnostics["signing_public_key"] = public[name]
            if adaptive:
                adaptive_trial.configure(definition)
        manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
        with serve(root, options, database, viewer, executor, startup_timeout=180) as (process, read, write):
            ledger = Ledger(database)
            trial = adaptive_trial if adaptive else (SignedTrial if signed else AtomicTrial)
            arms = {name: trial(read, write, transports[name], cases[name], ledger) for name in paths}
            reports = {name: held_trial(arm) for name, arm in arms.items()}
            direct = {name: {point: arms[name].predict(point) for point in report["predictions"]} for name, report in reports.items()}
            for name, arm in arms.items():
                assert len(arm.measurement_events) == 1 and arm.stage_calls == reads_per_point * len(arm.rows)
                reports[name]["measured"] = arm.measured.copy()
                reports[name]["diagnosticCalls"] = arm.stage_calls
                if axis_digest is not None:
                    assert ledger.initial(name)["learned_axis_memory_sha256"] == axis_digest
                    reports[name]["guards"] = verify_guards(arm, next(iter(reports[name]["predictions"])))
            stable = ledger.get("mcp")
            withdrawn = withdraw(arms["http"], direct["http"])
            assert ledger.get("mcp") == stable and same_predictions(arms["mcp"], reports["mcp"]["predictions"])
            process.kill()
            assert process.wait(timeout=20) < 0

    with providers(paths, keys, adaptive=provider_mode) as reopened, serve(
            root, options, database, viewer, executor, startup_timeout=180) as (_, read, write):
        for arm in arms.values():
            arm.reads, arm.writes = read, write
        assert ledger.get("mcp") == stable and same_predictions(arms["mcp"], reports["mcp"]["predictions"])
        if signed:
            arms["http"].reject_retired_readings()
        reports["http"]["recovery"] = recover(arms["http"], reopened["http"], direct["http"], withdrawn,
                                               reads_per_point=reads_per_point)
        assert same_predictions(arms["http"], reports["http"]["predictions"])

        # Retain the other scope while exercising the second transport's withdrawal.
        stable = ledger.get("http")
        withdrawn = withdraw(arms["mcp"], direct["mcp"])
        if signed:
            arms["mcp"].reject_retired_readings()
        reports["mcp"]["recovery"] = recover(arms["mcp"], reopened["mcp"], direct["mcp"], withdrawn,
                                              reads_per_point=reads_per_point)
        assert ledger.get("http") == stable and same_predictions(arms["http"], reports["http"]["predictions"])
        assert same_predictions(arms["mcp"], reports["mcp"]["predictions"])
        if verify_backup:
            backup = root / "backup.sqlite"
            saved_backup = {name: ledger.get(name) for name in arms}
            ledger.backup(backup)
        if adaptive:
            for name, arm in arms.items():
                reports[name]["challengeCounts"] = arm.challenge_counts
            stable = ledger.get("mcp")
            reports["http"]["policyRace"] = arms["http"].check_policy_race(paths["http"])
            assert ledger.get("mcp") == stable and same_predictions(arms["mcp"], reports["mcp"]["predictions"])
        for name, arm in arms.items():
            reports[name]["rejectedPackets"] = arm.rejected_packets

    audit = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema",
                                                "--db", database, *common], timeout=180))
    assert audit == {name: arm.revision for name, arm in arms.items()}
    if verify_backup:
        backup_audit = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema",
                                                           "--db", backup, *common], timeout=180))
        assert backup_audit == {name: snapshot[0] for name, snapshot in saved_backup.items()}
        with serve(root, options, backup, viewer, executor, startup_timeout=180) as (_, read, write):
            restored = Ledger(backup)
            for name, arm in arms.items():
                arm.reads, arm.writes = read, write
                arm.revision = backup_audit[name]
                assert restored.get(name) == saved_backup[name]
                restored_state = saved_backup[name][1]
                arm.policy = restored_state["policy_versions"][-1]
                arm.measured = restored_state["measured"]
                assert same_predictions(arm, reports[name]["predictions"])
                reports[name]["backup"] = {"auditedRevision": arm.revision,
                                            "restoredHeldPredictions": len(reports[name]["predictions"])}
    return reports, audit


def run(checkpoint, weights, release):
    with TemporaryDirectory(prefix="rtm-signed-stage-") as folder:
        root = Path(folder)
        baseline, baseline_audit = run_mode(root / "baseline", checkpoint, weights, signed=False)
        signed, signed_audit = run_mode(root / "signed", checkpoint, weights, signed=True)
    for name, control in baseline.items():
        candidate = signed[name]
        for key in ("held", "measured", "diagnosticCalls", "outcomes", "predictions", "coverage", "brier"):
            assert control[key] == candidate[key], (name, key)
    return {"run": RUN, "releaseCommit": release, "signedStageAccepted": True, "baseline": baseline, "signed": signed,
            "baselineAudit": baseline_audit, "signedAudit": signed_audit}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint.resolve(), args.weights.resolve(), args.release), indent=2, sort_keys=True))
