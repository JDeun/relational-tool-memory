"""Collect two authenticated diagnostics and bind the second to the first."""

from copy import deepcopy
from hashlib import sha256

from .decimal_json import canonical_decimal_json
from .versioned_execution import (
    ToolProtocolError,
    stage_measurement_value,
    stage_receipt,
    valid_attempt,
    valid_stage_reading,
    valid_version,
    verify_stage_signatures,
)

ADAPTIVE_STAGE_MEASUREMENT = "adaptive-executed-stage"
ROUTE_CHALLENGES = ("common", "lane-0", "lane-1", "lane-2", "lane-3")


def valid_adaptive_reading(pair, point):
    return (isinstance(pair, dict) and pair.keys() == {"witness", "challenge"}
            and all(valid_stage_reading(reading, point) and "signature" in reading for reading in pair.values()))


def next_challenge(spec, plan_sha256, witness, point, version, scope, public_key):
    """Derive the one approved second request using the authenticated first read."""
    action, identity, digest, _ = resolve_challenge(spec, plan_sha256, witness, point, version, scope, public_key)
    return action, identity, digest


def selective_branch(spec, witness):
    settings = spec["selective"]
    ordered = (*spec["route_bits"], *settings["history"], spec["witness"])
    steps = [setting["stage"] for setting in ordered]
    if len(witness["executed_steps"]) != len(steps) + 1 or witness["executed_steps"][:-1] != steps:
        raise ToolProtocolError("The selective diagnostic did not execute the approved stages in order.")
    high, low, old_a, old_b, recent_a, recent_b, proof, extra = (
        transition[2] for transition in witness["executed_transitions"])
    selected = settings["control" if proof else "repeat"]["stage"]
    if witness["executed_steps"][-1] != selected:
        raise ToolProtocolError("The signed selective diagnostic does not match the witness branch.")
    decision = [old_a + old_b, recent_a + recent_b, proof, extra]
    branch = 1 + 2 * high + low if decision in settings["route_when"] else 0
    return branch, (settings["channel"], extra)


def resolve_challenge(spec, plan_sha256, witness, point, version, scope, public_key):
    """Resolve the next request and any current measurement obtained in the first read."""
    binding = {"scope": scope, "request_sha256": spec["witness_requests"][point]}
    stage_receipt(witness, point, version, **binding)
    verify_stage_signatures([witness], plan_sha256, public_key)
    if spec.get("require_same_policy_instance") and "policy_instance_sha256" not in witness:
        raise ToolProtocolError("The witness requires a signed policy instance.")
    if "selective" in spec:
        branch, first_value = selective_branch(spec, witness)
    else:
        bits = [stage_measurement_value(witness, point, version, **binding, settings=setting)
                for setting in (*spec["route_bits"], spec["current"], spec["witness"])]
        high, low, current, witnessed = bits
        branch = 1 + 2 * high + low if current and witnessed else 0
        first_value = None
        fallback = spec.get("stale_fallback")
        if not current and fallback is not None:
            value = stage_measurement_value(witness, point, version, **binding, settings=fallback["common"])
            first_value = (fallback["channel"], value)
            branch = 1 + fallback["lane"]
    identity = spec["challenge_requests"][point][branch]
    payload = ["rtm/adaptive-stage-challenge/1", plan_sha256, point, witness["signature"], identity]
    digest = sha256(canonical_decimal_json(payload).encode("ascii")).hexdigest()
    return ROUTE_CHALLENGES[branch], identity, digest, first_value


def accept_challenge(reading, point, version, scope, public_key, identity, digest, *, policy_instance=None):
    receipt = stage_receipt(reading, point, version, scope=scope, request_sha256=identity)
    verify_stage_signatures([reading], digest, public_key)
    if policy_instance is not None and reading.get("policy_instance_sha256") != policy_instance:
        raise ToolProtocolError("The signed challenge must use the policy instance confirmed by the witness.")
    return receipt


def _conflict(reading, point, version):
    if isinstance(reading, dict) and reading.get("status") == "policy_changed":
        if (reading.keys() != {"point", "policy_version", "status"}
                or type(reading["point"]) is not int or reading["point"] != point
                or not valid_version(reading["policy_version"]) or reading["policy_version"] == version):
            raise ToolProtocolError("The provider did not confirm the point and changed policy for this reading.")
        return {"status": "policy_changed", "policy_version": reading["policy_version"]}
    return None


def collect_adaptive_measurement(ticket, *, scope, read):
    """Call read(action, point, signature_binding) twice per completed point."""
    if (not isinstance(ticket, dict) or ticket.keys() != {"revision", "plan", "policy_version"}
            or not valid_version(ticket["policy_version"])):
        raise ValueError("Expected a policy-bound measurement ticket.")
    plan, version = ticket["plan"], ticket["policy_version"]
    if (not isinstance(plan, dict) or plan.get("sample_format") != ADAPTIVE_STAGE_MEASUREMENT
            or not valid_attempt(plan.get("plan_sha256")) or not valid_attempt(plan.get("signing_public_key"))
            or type(plan.get("point_count")) is not int or not 1 <= plan["point_count"] <= 128):
        raise ValueError("Expected an approved adaptive measurement plan.")
    spec, root, key = plan["adaptive_route"], plan["plan_sha256"], plan["signing_public_key"]
    readings = []
    attempts = set()
    for point in range(plan["point_count"]):
        witness = read("witness", point, root)
        if changed := _conflict(witness, point, version):
            return changed
        witness = deepcopy(witness)
        action, identity, digest = next_challenge(spec, root, witness, point, version, scope, key)
        challenge = read(action, point, digest)
        if changed := _conflict(challenge, point, version):
            return changed
        instance = witness["policy_instance_sha256"] if spec.get("require_same_policy_instance") else None
        receipt = accept_challenge(challenge, point, version, scope, key, identity, digest, policy_instance=instance)
        pair_attempts = {witness["receipt"]["attempt"], receipt["attempt"]}
        if len(pair_attempts) != 2 or attempts & pair_attempts:
            raise ToolProtocolError("A signed attempt must identify just one planned read.")
        attempts.update(pair_attempts)
        readings.append({"witness": witness, "challenge": deepcopy(challenge)})
    return {"status": "completed", "policy_version": version, "instrument": plan["instrument"],
            "plan_sha256": root, "adaptive_readings": readings}
