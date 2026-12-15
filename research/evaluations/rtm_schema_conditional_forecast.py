"""Confirm a newly discovered request condition through the durable Qwen service."""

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
from rtm_schema_joint_rollover import AdaptiveTrial
from rtm_schema_release import event, serve

TRIALS = {"http": (188, 4, 7, ["tests", "serial"]), "mcp": (8, 5, 0, ["batch", "sequence"])}


def intervene(arm, *, test_stale=False):
    results = []
    while (plan := arm.ticket("probe")) is not None:
        assert len(results) < 50 and plan["joint_hypothesis_probe"]
        point = plan["point"]
        decision = arm.execute_point(point)
        proof = arm.record("intervention", "probe", point=point, rejected=decision, plan_sha256=plan["plan_sha256"])
        arm.touched.add(point)
        results.append({"plan": plan, "event": proof})
        if test_stale and len(results) == 1:
            repeated = arm.execute_point(point)
            receipt = arm.receipts.pop(point)
            old = event(arm.schema, receipt["attempt"], arm.revision, "probe", point=point, rejected=repeated,
                        policy_version=arm.policy, plan_sha256=plan["plan_sha256"], receipt=receipt)
            status, body = arm.request("POST", "events", old)
            assert status == 409 and body["error"] == "stale_probe", (status, body)
    return results


def qualify(arm, role, cut, path, *, context_condition=False):
    active = {point for point, row in enumerate(arm.rows) if row["bad"]}
    for point in sorted(active):
        if arm.rows[point]["batch"] == 0:
            arm.observe(point)
    arm.acquire(verify_stale=True)
    before = supplier.read_all(arm, active)
    assert all(reply["status"] == "abstained" for reply in before.values())
    probes = intervene(arm, test_stale=True)
    held = sorted(active - arm.touched)
    counts = [sum((arm.rows[point]["batch"] < cut) == lower for point in held) for lower in (True, False)]
    assert min(counts) >= 12
    forecasts = supplier.read_all(arm, held)
    sealed = sha256(supplier.canonical(forecasts).encode()).hexdigest()
    prediction = {"path": path, "operator": "<", "threshold": cut}
    if context_condition:
        prediction["location"] = "context"
    for reply in forecasts.values():
        assert reply["status"] == "tentative" and reply["request_condition"] == prediction, (role, reply)
    actuals = {point: arm.execute_point(point) for point in held}
    assert sealed == sha256(supplier.canonical(forecasts).encode()).hexdigest()
    hardest = max(abs(forecasts[point]["probability"] - result) for point, result in actuals.items())
    assert hardest <= .002
    return {"probes": probes, "countsBelowAndAbove": counts, "forecasts": forecasts, "actuals": actuals,
            "heldReceipts": {point: arm.receipts[point] for point in held}, "forecastDigest": sealed,
            "largestDeltaFromDirectTable": hardest}


def withdraw_and_restore(arm, peer, result, peer_expected, role, cut, variant):
    held = result["forecasts"]
    label = supplier.CUBE_ALIASES[role][variant]
    probe = next(probe for probe in result["probes"] if (row := arm.rows[probe["event"]["point"]])["batch"] == cut
                 and row["profile"] == label)
    target = probe["event"]
    arm.record("withdraw-request-condition", "retract", target=target["event_id"])
    withheld = supplier.read_all(arm, held)
    assert all(reply["status"] == "abstained" for reply in withheld.values())
    assert supplier.read_all(peer, peer_expected) == peer_expected
    new = intervene(arm)
    assert new and any(proof["event"]["point"] == target["point"] for proof in new)
    restored = supplier.read_all(arm, held)
    newly_observed = held.keys() & {proof["event"]["point"] for proof in new}
    expected = {point: {**reply, "revision": arm.revision,
                        "status": "certified" if point in newly_observed else reply["status"]}
                for point, reply in held.items()}
    assert restored == expected
    assert supplier.read_all(peer, peer_expected) == peer_expected
    result = {"target": target, "recovery": new, "forecasts": restored, "withheld": len(withheld),
              "peerForecastsUnchanged": len(peer_expected)}
    if newly_observed:
        result["promotedHeldPoints"] = sorted(newly_observed)
    return result


def run(checkpoint, weights, release):
    with TemporaryDirectory(prefix="rtm-product-request-condition-") as folder, ExitStack() as stack:
        root = Path(folder)
        cases, adapters, signatures = {}, {}, {}
        for role, (mask, cut, variant, _) in TRIALS.items():
            database = root / f"{role}.sqlite"
            supplier.initialize_provider(database, mask=mask)
            if role == "http":
                transport = stack.enter_context(persistent_http_tool(
                    publication=supplier.PROTOCOL_API, endpoint=supplier.ENDPOINT,
                    provider=partial(supplier.provider, database, role, cube=True, request_condition=(cut, variant))))
            else:
                transport = stack.enter_context(grouped.mcp_tool(
                    supplier.__file__, arguments=(str(database), "--cube", "--request-condition", str(cut), str(variant)),
                    structured=True))
            cases[role], schema = supplier.declaration(role, cube=True, replicas=8)
            cases[role][0].update(adaptive_joint_probes=True, require_complete_joint_grid=True,
                                  three_role_joint_readout=True, discover_request_condition=True)
            adapters[role], signatures[role] = supplier.provider_adapter(role, schema, transport, cube=True)

        viewer, executor = token_hex(24), token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        manifest, ledger = root / "scopes.json", root / "ledger.sqlite"
        manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(part for scope in supplier.SCOPES.values() for part in ("--versioned-execution-scope", scope)))
        with serve(root, options, ledger, viewer, executor, startup_timeout=280) as (process, read, write):
            arms = {role: AdaptiveTrial(read, write, adapters[role], cases[role]) for role in TRIALS}
            results = {role: qualify(arms[role], role, cut, path) for role, (_, cut, _, path) in TRIALS.items()}
            stable = {role: result["forecasts"] for role, result in results.items()}
            for role, (_, cut, variant, _) in TRIALS.items():
                peer = next(name for name in TRIALS if name != role)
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
        return {"run": 639, "release": release, "suppliers": results, "auditedRevisions": audit,
                "restoredAfterRestart": True, "verifiedSignatures": {role: len(ids) for role, ids in signatures.items()}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--release", required=True)
    options = cli.parse_args()
    print(json.dumps(run(options.checkpoint, options.weights, options.release), indent=2, sort_keys=True))
