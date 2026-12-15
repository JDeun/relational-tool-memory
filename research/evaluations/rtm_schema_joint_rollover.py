"""Replay changing provider policies through the product joint reader and an exact control."""

import argparse
from contextlib import ExitStack, closing
from fractions import Fraction
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from secrets import token_hex
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

import rtm_grouped_memory_training as grouped
import rtm_schema_joint_readout as supplier
from rtm_matched_route_revalidation import persistent_http_tool
from rtm_model.hypothesis_slots import FAMILIES
from rtm_schema_release import event, serve
from rtm_schema_versioned_execution import attempt_id
from rtm_service.ledger import Ledger
from rtm_unlogged_conditions import brier

RUN = 623
NEXT_VERSION = "supplier-2026-12-v2"
START_MASKS = {"http": 6, "mcp": 8}
CHANGED_MASKS = {"http": 9, "mcp": 7}


class AdaptiveTrial(supplier.SupplierTrial):
    def evidence_source(self, identity, kind):
        return identity if kind in ("observe", "probe") else super().evidence_source(identity, kind)

    def run_plan(self, *, seeds):
        assert self.predict(0)["status"] == "abstained"
        for point in seeds:
            self.observe(point)
        self.acquire(verify_stale=True)
        assert self.measured.keys() == set(self.channels)
        for number in range(4):
            plan = self.ticket("probe")
            if plan is None:
                break
            assert plan["joint_hypothesis_probe"] is True
            point = plan["point"]
            outcome = self.execute_point(point)
            receipt = self.record(f"joint-{number}", "probe", point=point, rejected=outcome, plan_sha256=plan["plan_sha256"])
            self.probes.append(receipt)
            self.touched.add(point)
            assert self.request("POST", "events", receipt) == (200, {"revision": self.revision, "replayed": True})
            if number == 0:
                repeated = self.execute_point(point)
                proof = self.receipts.pop(point)
                stale = event(self.schema, proof["attempt"], self.revision, "probe", point=point, rejected=repeated,
                              policy_version=self.policy, plan_sha256=plan["plan_sha256"], receipt=proof)
                status, reject = self.request("POST", "events", stale)
                assert status == 409 and reject["error"] == "stale_probe", (status, reject)
        assert self.ticket("probe") is None


def exact_control(ledger, arm, prior, points, revision):
    stored_revision, state = ledger.get(arm.name)
    assert stored_revision == revision == arm.revision
    assert state["policy_versions"][-1] == arm.policy and state["joint_hypothesis_readout"]
    assert state["measured"].keys() == set(arm.channels)
    assert all(list(state["measured"][name]) == arm.measured[name] for name in arm.channels)

    def fields(index):
        a, b = (state["measured"][name][index] for name in arm.channels)
        return 2 * a + b, arm.rows[index]["bad"]

    def outcome(mask, context):
        index, tested = context
        return tested & ((mask >> index) & 1)

    known = tuple((fields(row["point"]), row["rejected"]) for _, row in state["evidence"])
    assert known and any(row["kind"] == "intervention" for _, row in state["evidence"])
    masses = {mask: Fraction(str(prior[name])) / len(masks) for name, masks in FAMILIES.items() for mask in masks
              if all(outcome(mask, context) == result for context, result in known)}
    total = sum(masses.values())
    assert total > 0
    return {index: sum(weight * outcome(mask, fields(index)) for mask, weight in masses.items()) / total
            for index in points}, len(masses)


def assess(ledger, arm, prior, seed):
    arm.run_plan(seeds=(0, 12, 24, 36, 6, seed))
    held = tuple(sorted(set(range(len(arm.rows))) - arm.touched))
    assert len(held) >= 12 and arm.probes
    forecasts = supplier.read_all(arm, held)
    assert all(reply["status"] == "tentative" and reply["revision"] == arm.revision for reply in forecasts.values()), forecasts
    direct, masks = exact_control(ledger, arm, prior, held, arm.revision)
    structural = {index: arm.predict(index, "forecast") for index in held}
    probabilities = {index: (forecasts[index]["probability"], float(direct[index]), structural[index].get("probability"))
                     for index in held}
    seal = sha256(supplier.canonical(probabilities).encode()).hexdigest()
    truth = {index: arm.execute_point(index) for index in held}
    assert seal == sha256(supplier.canonical(probabilities).encode()).hexdigest()
    delta = max(abs(values[0] - values[1]) for values in probabilities.values())
    assert delta <= .002
    outcome = list(truth.values())
    methods = {kind: brier([values[column] for values in probabilities.values()], outcome)
               for column, kind in enumerate(("joint", "direct", "structural"))}
    return {"forecasts": forecasts, "predictionsBeforeOutcome": probabilities, "outcomes": truth,
            "sealedPredictionDigest": seal, "held": len(held), "interventions": len(arm.probes), "survivingMasks": masks,
            "brier": methods, "maximumExactControlDelta": delta,
            "matchedDecisions": sum(int((values[0] >= .5) == (values[1] >= .5)) for values in probabilities.values())}


def advance(database, mask):
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE policy SET version = ?, mask = ?", (NEXT_VERSION, mask))


def roll(ledger, arm, database, prior, previous, role):
    index = next(iter(previous["forecasts"]))
    previous_receipt = arm.receipts[index]
    old_version = arm.policy
    advance(database, CHANGED_MASKS[role])
    probe = arm.query(index)
    new_version = arm.snapshot(probe)["policy_version"]
    assert new_version == NEXT_VERSION and new_version != old_version
    assert arm.request("POST", "hypothesis-forecast", {**probe, "policy_version": new_version}) == (
        200, {"status": "abstained", "revision": arm.revision})
    stale_attempt = attempt_id(arm.name, "previous-policy", index)
    stale = arm.conditional(probe, old_version, stale_attempt)
    assert stale == {"status": "policy_changed", "attempt": stale_attempt, "policy_version": new_version}
    with closing(sqlite3.connect(database)) as db:
        assert not db.execute("SELECT 1 FROM attempts WHERE id=?", (stale_attempt,)).fetchone()
    arm.policy = new_version
    arm.record(f"epoch-{new_version}", "policy_epoch")
    old = event(arm.schema, previous_receipt["attempt"], arm.revision, "observe", point=index,
                rejected=previous_receipt["outcome"], policy_version=old_version, receipt=previous_receipt)
    status, error = arm.request("POST", "events", old)
    assert status == 409 and error["error"] == "evidence_policy_version_conflict", (status, error)
    arm.measured.clear()
    arm.touched.clear()
    arm.probes.clear()
    arm.actuals.clear()
    arm.receipts.clear()
    for version in (old_version, new_version):
        assert arm.request("POST", "hypothesis-forecast", {**arm.query(index), "policy_version": version}) == (
            200, {"status": "abstained", "revision": arm.revision})
    last_seed = 30 if role == "http" else 42
    return assess(ledger, arm, prior, last_seed)


def run(checkpoint, weights, release, adaptive_probes=False):
    with TemporaryDirectory(prefix="rtm-joint-rollover-") as folder, ExitStack() as resources:
        root = Path(folder)
        databases = {role: root / f"{role}.sqlite" for role in START_MASKS}
        for role, database in databases.items():
            supplier.initialize_provider(database, mask=START_MASKS[role])
        endpoints = {"http": resources.enter_context(persistent_http_tool(
                         publication=supplier.PROTOCOL_API, endpoint=supplier.ENDPOINT,
                         provider=partial(supplier.provider, databases["http"], "http"))),
                     "mcp": resources.enter_context(grouped.mcp_tool(supplier.__file__,
                                                                    arguments=(str(databases["mcp"]),), structured=True))}
        cases = {role: supplier.declaration(role) for role in START_MASKS}
        if adaptive_probes:
            for case, _ in cases.values():
                case[0]["adaptive_joint_probes"] = True
        clients = {role: supplier.provider_adapter(role, schema, endpoints[role]) for role, (_, schema) in cases.items()}
        priors = {role: config[0]["hypothesis_prior"] for role, (config, _) in cases.items()}
        viewer, executor = token_hex(24), token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        manifest, database = root / "scopes.json", root / "ledger.sqlite"
        manifest.write_text(json.dumps({"scopes": [case[0] for case, _ in cases.values()]}))
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(item for scope in supplier.SCOPES.values() for item in ("--versioned-execution-scope", scope)))
        ledger = Ledger(database)
        trial = AdaptiveTrial if adaptive_probes else supplier.SupplierTrial
        with serve(root, options, database, viewer, executor, startup_timeout=280) as (process, read, write):
            arms = {role: trial(read, write, clients[role][0], case) for role, (case, _) in cases.items()}
            initial = {role: assess(ledger, arm, priors[role], 30 if role == "http" else 42) for role, arm in arms.items()}
            current = dict(initial)
            rolled = {}
            for role, arm in arms.items():
                unaffected = next(name for name in arms if name != role)
                control = current[unaffected]["forecasts"]
                rolled[role] = roll(ledger, arm, databases[role], priors[role], initial[role], role)
                current[role] = rolled[role]
                assert supplier.read_all(arms[unaffected], control) == control
                both = initial[role]["outcomes"].keys() & rolled[role]["outcomes"].keys()
                assert len(both) >= 12
                rolled[role]["changedOnCommonHoldout"] = sum(initial[role]["outcomes"][i] != rolled[role]["outcomes"][i] for i in both)
                assert rolled[role]["changedOnCommonHoldout"] >= 4
            supplier.stop(process)
        with serve(root, options, database, viewer, executor, startup_timeout=280) as (_, read, write):
            for role, arm in arms.items():
                arm.reads, arm.writes = read, write
                assert supplier.read_all(arm, rolled[role]["forecasts"]) == rolled[role]["forecasts"]
        audit = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema", "--db",
                                                    database, *common], timeout=280))
        assert audit == {arm.name: arm.revision for arm in arms.values()}
        return {"run": 626 if adaptive_probes else RUN, "release": release, "initial": initial, "replacement": rolled, "auditedRevisions": audit,
                "verifiedSupplierSignatures": {role: len(evidence) for role, (_, evidence) in clients.items()},
                "staleExecutionRejected": 2, "staleEvidenceRejected": 2, "scopesIsolated": 2, "restartRecovered": True,
                **({"staleProbeBindingsRejected": 4} if adaptive_probes else {})}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--adaptive-probes", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.release, args.adaptive_probes), sort_keys=True, indent=2))
