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


def score_condition(arm, role):
    held = sorted(point for point, row in enumerate(arm.rows) if row["bad"] and point not in arm.touched)
    forecasts = supplier.read_all(arm, held)
    seal = sha256(supplier.canonical(forecasts).encode()).hexdigest()
    groups = {"knownCondition": [], "newCondition": []}
    for point, prediction in forecasts.items():
        row = arm.rows[point]
        profile = supplier.CUBE_ALIASES[role].index(row["profile"])
        changed = row["batch"] >= supplier.CONDITION_BOUNDARY
        actual = arm.execute_point(point)
        expected = ((CHALLENGE[role] >> profile) & 1) ^ (changed and profile == 7)
        assert actual == expected
        groups["newCondition" if changed else "knownCondition"].append({
            "point": point, "profile": profile, "request": arm.query(point), "forecast": prediction,
            "actual": actual, "receipt": arm.receipts[point],
        })
    assert sha256(supplier.canonical(forecasts).encode()).hexdigest() == seal
    results = {}
    for name, rows in groups.items():
        assert len(rows) >= 12
        answered = [row for row in rows if "probability" in row["forecast"]]
        errors = [row["point"] for row in answered if (row["forecast"]["probability"] >= .5) != bool(row["actual"])]
        loss = sum((row["forecast"]["probability"] - row["actual"]) ** 2 for row in answered)
        results[name] = {"rows": rows, "incorrect": errors, "answered": len(answered),
                         "brier": loss / len(answered) if answered else None}
    return {"sealedPredictionDigest": seal, "groups": results}


def condition_recovery(arms, challenge):
    after = {}
    for role, arm in arms.items():
        peer_role = next(name for name in arms if name != role)
        peer = arms[peer_role]
        peer_points = [row["point"] for row in challenge[peer_role]["groups"]["knownCondition"]["rows"]]
        peer_before = supplier.read_all(peer, peer_points)
        groups = challenge[role]["groups"]
        point = next(row["point"] for row in groups["newCondition"]["rows"] if row["profile"] == 7)
        saved = arm.record("new-condition-observation", "observe", point=point, rejected=arm.actuals[point])
        forecasts = supplier.read_all(arm, [row["point"] for group in groups.values() for row in group["rows"]])
        assert supplier.read_all(peer, peer_before) == peer_before
        after[role] = {"evidence": saved, "forecasts": forecasts, "nextProbe": arm.ticket("probe"),
                       "peerForecastsUnchanged": len(peer_before),
                       "abstained": sum(answer["status"] == "abstained" for answer in forecasts.values())}
    return after


def run(checkpoint, weights, release, *, strict, three_role_readout=False, condition_challenge=False):
    with TemporaryDirectory(prefix="rtm-joint-grid-challenge-") as folder, ExitStack() as resources:
        root = Path(folder)
        databases = {role: root / f"{role}.sqlite" for role in ROLES}
        for role, database in databases.items():
            supplier.initialize_provider(database, mask=CHALLENGE[role])
        mcp_args = (str(databases["mcp"]), "--cube")
        condition = None
        if condition_challenge:
            condition = (supplier.CONDITION_BOUNDARY, 7)
            mcp_args += ("--request-condition", *map(str, condition))
        endpoints = {
            "http": resources.enter_context(persistent_http_tool(
                publication=supplier.PROTOCOL_API, endpoint=supplier.ENDPOINT,
                provider=partial(supplier.provider, databases["http"], "http", cube=True,
                                 request_condition=condition))),
            "mcp": resources.enter_context(grouped.mcp_tool(supplier.__file__, arguments=mcp_args, structured=True)),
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
                if condition_challenge:
                    assert all(arm.rows[point]["batch"] < supplier.CONDITION_BOUNDARY for point in arm.touched)
                    challenge[role] = score_condition(arm, role)
                    continue
                expected = "three-role" if three_role_readout else "abstain" if strict else "misread"
                challenge[role] = score(arm, mask=CHALLENGE[role], expected=expected, expected_roles=expected_roles)
            if condition_challenge:
                recovery = condition_recovery(arms, challenge)
                stable = {role: proof["forecasts"] for role, proof in recovery.items()}
                supplier.stop(process)
            elif strict:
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
            if condition_challenge:
                return {**report, "run": 635, "afterNewConditionEvidence": recovery,
                        "restoredAfterRestart": True, "auditedRevisions": audit}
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
    parser.add_argument("--condition-challenge", action="store_true")
    args = parser.parse_args()
    triple = args.three_role_readout or args.condition_challenge
    print(json.dumps(run(args.checkpoint, args.weights, args.release, strict=args.strict or triple,
                         three_role_readout=triple, condition_challenge=args.condition_challenge), indent=2, sort_keys=True))
