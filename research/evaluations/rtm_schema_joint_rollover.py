"""Replay changing provider policies through the product joint reader and an exact control."""

import argparse
from contextlib import ExitStack, closing
from fractions import Fraction
from functools import partial
from hashlib import sha256
from itertools import combinations, product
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
CUBE_POLICIES = {"initial": {"http": ((0, 1), 6), "mcp": ((1, 2), 8)},
                 "replacement": {"http": ((0, 2), 8), "mcp": ((0, 1), 6)},
                 "one-role": {"http": ((0, 1), 12), "mcp": ((1, 2), 12)}}
SHARED_SOURCE = "controlled-shared-worker-batch"


class AdaptiveTrial(supplier.SupplierTrial):
    def evidence_source(self, identity, kind):
        return identity if kind in ("observe", "probe") else super().evidence_source(identity, kind)

    def run_plan(self, *, seeds):
        assert self.predict(0)["status"] == "abstained"
        for point in seeds:
            self.observe(point)
        self.acquire(verify_stale=True)
        assert self.measured.keys() == set(self.channels)
        for number in range(8 if len(self.channels) == 3 else 4):
            plan = self.ticket("probe")
            if plan is None or "confirm_instruments" in plan:
                break
            assert plan.get("joint_hypothesis_probe") is True, (self.name, self.policy, plan)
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
        self.confirm_sources()

    def confirm_sources(self):
        assert self.ticket("probe") is None


class SharedSourceControl(AdaptiveTrial):
    expect_abstention = True

    def run_plan(self, *, seeds):
        self.source_confirmations = []
        super().run_plan(seeds=seeds)

    def evidence_source(self, identity, kind):
        return SHARED_SOURCE if kind in ("observe", "probe") else super().evidence_source(identity, kind)


class SharedSourceRecovery(SharedSourceControl):
    expect_abstention = False

    def confirm_sources(self):
        held = set(range(len(self.rows))) - self.touched
        before = supplier.read_all(self, held)
        assert len(held) >= 12 and all(reply["status"] == "abstained" for reply in before.values())
        for _ in range(2):
            plan = self.ticket("probe")
            if plan is None:
                break
            assert plan["joint_hypothesis_probe"] and plan["confirm_instruments"]
            assert plan["independent_of_sources"] == [SHARED_SOURCE]
            point = plan["point"]
            rejected = self.execute_point(point)
            dependent = self.receipts.pop(point)
            body = event(self.schema, dependent["attempt"], self.revision, "probe", point=point, rejected=rejected,
                         policy_version=self.policy, plan_sha256=plan["plan_sha256"], receipt=dependent, source=SHARED_SOURCE)
            status, error = self.request("POST", "events", body)
            assert status == 409 and error["error"] == "probe_source_conflict", (status, error)
            assert self.ticket("probe") == plan
            assert self.execute_point(point) == rejected
            independent = self.receipts.pop(point)
            assert dependent["attempt"] != independent["attempt"]
            entry = {**body, "event_id": independent["attempt"], "receipt": independent, "source": independent["attempt"]}
            status, reply = self.request("POST", "events", entry)
            assert status == 201, reply
            self.revision = reply["revision"]
            self.probes.append(entry)
            self.touched.add(point)
            assert self.request("POST", "events", entry) == (200, {"revision": self.revision, "replayed": True})
            self.source_confirmations.append({"point": point, "roles": plan["confirm_instruments"],
                                              "rejectedDependentReceipt": dependent["attempt"],
                                              "acceptedIndependentReceipt": independent["attempt"]})
        assert self.source_confirmations and self.ticket("probe") is None


def truth_table(pair, mask, width):
    first, second = pair
    return tuple((mask >> (2 * bits[first] + bits[second])) & 1 for bits in product((0, 1), repeat=width))


def exact_control(ledger, arm, prior, points, revision):
    stored_revision, state = ledger.get(arm.name)
    assert stored_revision == revision == arm.revision
    assert state["policy_versions"][-1] == arm.policy and state["joint_hypothesis_readout"]
    assert state["measured"].keys() == set(arm.channels)
    assert all(list(state["measured"][name]) == arm.measured[name] for name in arm.channels)

    def fields(index):
        profile = sum(state["measured"][name][index] << bit for bit, name in enumerate(reversed(arm.channels)))
        return profile, arm.rows[index]["bad"]

    def outcome(table, context):
        index, tested = context
        return tested & table[index]

    known = tuple((fields(row["point"]), row["rejected"]) for _, row in state["evidence"])
    assert known and any(row["kind"] == "intervention" for _, row in state["evidence"])
    width = len(arm.channels)
    pairs = tuple(combinations(range(width), 2))
    masses = {}
    for pair in pairs:
        for name, masks in FAMILIES.items():
            for mask in masks:
                table = truth_table(pair, mask, width)
                masses[table] = masses.get(table, 0) + Fraction(str(prior[name])) / (len(masks) * len(pairs))
    if width == 3:
        masses[(0,) * 8] = masses[(1,) * 8] = Fraction(1, 16)
    masses = {table: weight for table, weight in masses.items()
              if all(outcome(table, context) == result for context, result in known)}
    total = sum(masses.values())
    assert total > 0
    return {index: sum(weight * outcome(table, fields(index)) for table, weight in masses.items()) / total
            for index in points}, len(masses)


def assess(ledger, arm, prior, seed, *, expected_instruments=None, one_role=False):
    arm.run_plan(seeds=(0, 12, 24, 36, 6, seed))
    held = tuple(sorted(set(range(len(arm.rows))) - arm.touched))
    assert len(held) >= 12 and arm.probes
    forecasts = supplier.read_all(arm, held)
    mode = "abstained" if one_role or getattr(arm, "expect_abstention", False) else "tentative"
    assert all(reply["status"] == mode and reply["revision"] == arm.revision for reply in forecasts.values()), forecasts
    if expected_instruments is not None:
        assert all(set(reply["instruments"]) == expected_instruments for reply in forecasts.values())
    if len(arm.channels) == 3:
        seed_profiles = tuple(sum(arm.measured[name][point] << bit for bit, name in enumerate(reversed(arm.channels)))
                              for point in (6, seed))
        observed = (arm.actuals[6], arm.actuals[seed])
        pairs = tuple(combinations(range(3), 2))
        alternatives = [pair for pair in pairs if any(
            tuple(truth_table(pair, mask, 3)[index] for index in seed_profiles) == observed
            for name in ("conjunction", "exclusive") for mask in FAMILIES[name])]
        assert len(alternatives) >= 2, alternatives
    direct, masks = exact_control(ledger, arm, prior, held, arm.revision)
    structural = {index: arm.predict(index, "forecast") for index in held}
    probabilities = {index: (forecasts[index].get("probability"), float(direct[index]), structural[index].get("probability"))
                     for index in held}
    seal = sha256(supplier.canonical(probabilities).encode()).hexdigest()
    truth = {index: arm.execute_point(index) for index in held}
    assert seal == sha256(supplier.canonical(probabilities).encode()).hexdigest()
    errors = [abs(values[0] - values[1]) for values in probabilities.values() if values[0] is not None]
    delta = max(errors, default=None)
    assert mode == "abstained" or delta <= .002
    outcome = list(truth.values())
    assert mode == "abstained" or all((forecasts[index]["probability"] >= .5) == bool(result)
                                     for index, result in truth.items())
    methods = {kind: brier([values[column] for values in probabilities.values()], outcome)
               for column, kind in enumerate(("joint", "direct", "structural"))}
    return {"forecasts": forecasts, "predictionsBeforeOutcome": probabilities, "outcomes": truth,
            "sealedPredictionDigest": seal, "held": len(held), "interventions": len(arm.probes), "survivingMasks": masks,
            "brier": methods, "maximumExactControlDelta": delta,
            "matchedDecisions": sum(values[0] is not None and (values[0] >= .5) == (values[1] >= .5)
                                    for values in probabilities.values()),
            **({"initialCompatibleRolePairs": [list(pair) for pair in alternatives]} if len(arm.channels) == 3 else {}),
            **({"sourceConfirmations": arm.source_confirmations} if isinstance(arm, SharedSourceControl) else {})}


def advance(database, mask, version):
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE policy SET version = ?, mask = ?", (version, mask))


def switch_policy(arm, database, previous, mask, version):
    index = next(iter(previous["forecasts"]))
    previous_receipt = arm.receipts[index]
    old_version = arm.policy
    advance(database, mask, version)
    probe = arm.query(index)
    new_version = arm.snapshot(probe)["policy_version"]
    assert new_version == version and new_version != old_version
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


def cube_mask(phase, role):
    pair, mask = CUBE_POLICIES[phase][role]
    return sum(value << index for index, value in enumerate(truth_table(pair, mask, 3)))


def run(checkpoint, weights, release, adaptive_probes=False, common_source=None, cube=False):
    with TemporaryDirectory(prefix="rtm-joint-rollover-") as folder, ExitStack() as resources:
        root = Path(folder)
        databases = {role: root / f"{role}.sqlite" for role in START_MASKS}
        for role, database in databases.items():
            supplier.initialize_provider(database, mask=cube_mask("initial", role) if cube else START_MASKS[role])
        mcp_arguments = (str(databases["mcp"]), "--cube") if cube else (str(databases["mcp"]),)
        endpoints = {"http": resources.enter_context(persistent_http_tool(
                         publication=supplier.PROTOCOL_API, endpoint=supplier.ENDPOINT,
                         provider=partial(supplier.provider, databases["http"], "http", cube=cube))),
                     "mcp": resources.enter_context(grouped.mcp_tool(supplier.__file__,
                                                                    arguments=mcp_arguments, structured=True))}
        cases = {role: supplier.declaration(role, cube=cube) for role in START_MASKS}
        if adaptive_probes:
            for case, _ in cases.values():
                case[0]["adaptive_joint_probes"] = True
        clients = {role: supplier.provider_adapter(role, schema, endpoints[role], cube=cube) for role, (_, schema) in cases.items()}
        priors = {role: config[0]["hypothesis_prior"] for role, (config, _) in cases.items()}
        viewer, executor = token_hex(24), token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        manifest, database = root / "scopes.json", root / "ledger.sqlite"
        manifest.write_text(json.dumps({"scopes": [case[0] for case, _ in cases.values()]}))
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(item for scope in supplier.SCOPES.values() for item in ("--versioned-execution-scope", scope)))
        ledger = Ledger(database)
        trial = {"control": SharedSourceControl, "recover": SharedSourceRecovery}.get(common_source)
        trial = trial or (AdaptiveTrial if adaptive_probes else supplier.SupplierTrial)

        def assess_case(arm, role, phase):
            seed = (66 if cube else 30) if role == "http" else 42
            one_role = phase == "one-role"
            expected = ({arm.channels[i] for i in CUBE_POLICIES[phase][role][0]} if cube and not one_role else None)
            return assess(ledger, arm, priors[role], seed, expected_instruments=expected, one_role=one_role)

        with serve(root, options, database, viewer, executor, startup_timeout=280) as (process, read, write):
            arms = {role: trial(read, write, clients[role][0], case) for role, (case, _) in cases.items()}
            initial = {role: assess_case(arm, role, "initial") for role, arm in arms.items()}
            current = dict(initial)
            rolled = {}
            for role, arm in arms.items():
                unaffected = next(name for name in arms if name != role)
                control = current[unaffected]["forecasts"]
                mask = cube_mask("replacement", role) if cube else CHANGED_MASKS[role]
                switch_policy(arm, databases[role], initial[role], mask, NEXT_VERSION)
                rolled[role] = assess_case(arm, role, "replacement")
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
            negative = {}
            if cube:
                for role, arm in arms.items():
                    unaffected = next(name for name in arms if name != role)
                    control = current[unaffected]["forecasts"]
                    switch_policy(arm, databases[role], rolled[role], cube_mask("one-role", role), "supplier-2026-12-v3")
                    negative[role] = assess_case(arm, role, "one-role")
                    current[role] = negative[role]
                    assert supplier.read_all(arms[unaffected], control) == control
        audit = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema", "--db",
                                                    database, *common], timeout=280))
        assert audit == {arm.name: arm.revision for arm in arms.values()}
        run_number = 628 if cube else 627 if common_source else 626 if adaptive_probes else RUN
        rollovers = 4 if cube else 2
        return {"run": run_number, "release": release, "initial": initial, "replacement": rolled, "auditedRevisions": audit,
                "verifiedSupplierSignatures": {role: len(evidence) for role, (_, evidence) in clients.items()},
                "staleExecutionRejected": rollovers, "staleEvidenceRejected": rollovers, "scopesIsolated": rollovers,
                "restartRecovered": True, **({"staleProbeBindingsRejected": 6 if cube else 4} if adaptive_probes else {}),
                **({"oneRoleControl": negative} if cube else {}),
                **({"commonSourceMode": common_source} if common_source else {})}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--adaptive-probes", action="store_true")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--common-source", choices=("control", "recover"))
    variants.add_argument("--three-candidates", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.release,
                         args.adaptive_probes or bool(args.common_source) or args.three_candidates,
                         args.common_source, args.three_candidates), sort_keys=True, indent=2))
