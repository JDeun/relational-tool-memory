"""Test a three-role policy that agrees with a fitted pair on sparse evidence."""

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
from rtm_matched_route_revalidation import persistent_http_tool
from rtm_schema_joint_rollover import AdaptiveTrial, CUBE_POLICIES, NEXT_VERSION, cube_mask, switch_policy
from rtm_schema_release import serve


ROLES = ("http", "mcp")
CHALLENGE = {"http": 188, "mcp": 8}
THREE_ROLE_REPLACEMENT = {"http": 150, "mcp": 128}
THREE_ROLE_REPLACEMENT_SEED = {"http": 54, "mcp": 90}


def score(arm, *, mask, expected, expected_roles=None):
    held = tuple(sorted(set(range(len(arm.rows))) - arm.touched))
    assert len(held) >= 12
    forecasts = supplier.read_all(arm, held)
    structural = {point: arm.predict(point, "forecast") for point in held}
    fixed_third = {}
    if expected == "three-role":
        third = sorted(arm.channels)[-1]
        bit = 1 << (len(arm.channels) - 1 - arm.channels.index(third))
        for point in held:
            profile, offset = divmod(point, 12)
            fixed_third[point] = arm.predict((profile & ~bit) * 12 + offset)
    seal_payload = [forecasts, structural, fixed_third] if fixed_third else [forecasts, structural]
    seal = sha256(supplier.canonical(seal_payload).encode()).hexdigest()
    actual = {point: arm.execute_point(point) for point in held}
    assert sha256(supplier.canonical(seal_payload).encode()).hexdigest() == seal
    for point, result in actual.items():
        assert result == (arm.rows[point]["bad"] & ((mask >> (point // 12)) & 1))
    errors = [point for point, reply in forecasts.items() if "probability" in reply
              and (reply["probability"] >= .5) != bool(actual[point])]
    structural_errors = [point for point, reply in structural.items() if "probability" in reply
                         and (reply["probability"] >= .5) != bool(actual[point])]
    active_coverage = sorted({point // 12 for point in arm.touched if arm.rows[point]["bad"]})
    if expected == "abstain":
        assert all(reply["status"] == "abstained" for reply in (*forecasts.values(), *structural.values()))
        assert len(active_coverage) == 8
    else:
        assert all(reply["status"] == "tentative" and set(reply["instruments"]) == expected_roles
                   for reply in forecasts.values())
        if expected == "misread":
            assert 7 not in active_coverage
            assert errors == [point for point in held if point // 12 == 7 and arm.rows[point]["bad"]]
            assert errors
        else:
            assert not errors and not structural_errors and len(active_coverage) == 8
    result = {"forecasts": forecasts, "structural": structural, "outcomes": actual, "incorrect": errors,
              "structuralIncorrect": structural_errors, "activeProfilesObserved": active_coverage,
              "interventions": len(arm.probes), "held": len(held), "sealedPredictionDigest": seal}
    if fixed_third:
        assert all(reply["status"] == "abstained" for reply in structural.values())
        assert all(reply["status"] in ("tentative", "certified") for reply in fixed_third.values())
        fixed_errors = [point for point, reply in fixed_third.items() if (reply["probability"] >= .5) != bool(actual[point])]
        maximum_error = max(abs(forecasts[point]["probability"] - value) for point, value in actual.items())
        assert maximum_error <= .002 and fixed_errors
        result.update(fixedThird=fixed_third, fixedThirdIncorrect=fixed_errors, maximumExactTableDelta=maximum_error)
    return result


def seed_and_plan(arm, role, *, seed=None):
    seed = seed if seed is not None else 66 if role == "http" else 42
    arm.run_plan(seeds=(0, 12, 24, 36, 6, seed))


def withdraw_and_restore(arm, original):
    target = arm.probes[0]
    arm.record("withdraw-grid-cell", "retract", target=target["event_id"])
    absent = supplier.read_all(arm, original)
    assert all(reply["status"] == "abstained" for reply in absent.values())
    assert all(arm.predict(point, "forecast")["status"] == "abstained" for point in original)
    plan = arm.ticket("probe")
    point = plan["point"]
    assert plan["joint_hypothesis_probe"] and point == target["point"]
    decision = arm.execute_point(point)
    assert decision == target["rejected"]
    arm.record("restore-grid-cell", "probe", point=point, rejected=decision, plan_sha256=plan["plan_sha256"])
    assert arm.ticket("probe") is None
    restored = supplier.read_all(arm, original)
    assert restored == {index: {**reply, "revision": arm.revision} for index, reply in original.items()}
    return restored


def run(checkpoint, weights, release, *, strict, three_role_readout=False):
    with TemporaryDirectory(prefix="rtm-joint-grid-challenge-") as folder, ExitStack() as resources:
        root = Path(folder)
        databases = {role: root / f"{role}.sqlite" for role in ROLES}
        for role, database in databases.items():
            supplier.initialize_provider(database, mask=CHALLENGE[role])
        endpoints = {
            "http": resources.enter_context(persistent_http_tool(
                publication=supplier.PROTOCOL_API, endpoint=supplier.ENDPOINT,
                provider=partial(supplier.provider, databases["http"], "http", cube=True))),
            "mcp": resources.enter_context(grouped.mcp_tool(
                supplier.__file__, arguments=(str(databases["mcp"]), "--cube"), structured=True)),
        }
        cases = {role: supplier.declaration(role, cube=True) for role in ROLES}
        for case, _ in cases.values():
            case[0]["adaptive_joint_probes"] = True
            if strict:
                case[0]["require_complete_joint_grid"] = True
            if three_role_readout:
                case[0]["three_role_joint_readout"] = True
        clients = {role: supplier.provider_adapter(role, schema, endpoints[role], cube=True)
                   for role, (_, schema) in cases.items()}
        viewer, executor = token_hex(24), token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        manifest, database = root / "scopes.json", root / "ledger.sqlite"
        manifest.write_text(json.dumps({"scopes": [case[0] for case, _ in cases.values()]}))
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(part for scope in supplier.SCOPES.values() for part in ("--versioned-execution-scope", scope)))
        challenge, recovery, stable = {}, {}, {}
        with serve(root, options, database, viewer, executor, startup_timeout=280) as (process, read, write):
            arms = {role: AdaptiveTrial(read, write, clients[role][0], case) for role, (case, _) in cases.items()}
            for role, arm in arms.items():
                expected_roles = (set(arm.channels) if three_role_readout else
                                  {arm.channels[index] for index in CUBE_POLICIES["initial"][role][0]})
                seed_and_plan(arm, role)
                expected = "three-role" if three_role_readout else "abstain" if strict else "misread"
                challenge[role] = score(arm, mask=CHALLENGE[role], expected=expected, expected_roles=expected_roles)
            if strict:
                stable.update({role: result["forecasts"] for role, result in challenge.items()})
                for role, arm in arms.items():
                    other = next(name for name in arms if name != role)
                    expected_roles = (set(arm.channels) if three_role_readout else
                                      {arm.channels[index] for index in CUBE_POLICIES["initial"][role][0]})
                    mask = THREE_ROLE_REPLACEMENT[role] if three_role_readout else cube_mask("initial", role)
                    switch_policy(arm, databases[role], challenge[role], mask, NEXT_VERSION)
                    seed_and_plan(arm, role, seed=THREE_ROLE_REPLACEMENT_SEED[role] if three_role_readout else None)
                    recovery[role] = score(arm, mask=mask, expected="three-role" if three_role_readout else "recover",
                                           expected_roles=expected_roles)
                    stable[role] = withdraw_and_restore(arm, recovery[role]["forecasts"])
                    assert supplier.read_all(arms[other], stable[other]) == stable[other]
                supplier.stop(process)
        report = {"run": 630 if three_role_readout else 629, "release": release, "completeGrid": strict, "challenged": challenge,
                  "verifiedSupplierSignatures": {role: len(evidence) for role, (_, evidence) in clients.items()}}
        if strict:
            with serve(root, options, database, viewer, executor, startup_timeout=280) as (_, read, write):
                for role, arm in arms.items():
                    arm.reads, arm.writes = read, write
                    assert supplier.read_all(arm, stable[role]) == stable[role]
            audit = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema",
                                                        "--db", database, *common], timeout=280))
            assert audit == {arm.name: arm.revision for arm in arms.values()}
            report.update(recovered=recovery, restoredAfterRestart=True, restoredAfterRetraction=stable,
                          auditedRevisions=audit, staleExecutionRejected=2, staleEvidenceRejected=2, scopesIsolated=2)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--three-role-readout", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.release, strict=args.strict or args.three_role_readout,
                         three_role_readout=args.three_role_readout), indent=2, sort_keys=True))
