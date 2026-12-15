"""Pair a scoped RTM forecast with a tool's own atomic version precondition."""

import re
from copy import deepcopy
from hashlib import sha256

from .decimal_json import canonical_decimal_json

_VERSION = re.compile(r"[A-Za-z0-9._~-]{1,128}")
_ATTEMPT = re.compile(r"[0-9a-f]{64}")
_SCOPE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_FAILURE_CODE = re.compile(r"[a-z][a-z0-9_-]{0,47}")
_SIGNATURE = re.compile(r"[0-9a-f]{128}")
_REQUEST_FIELDS = {"payload", "context", "schema_sha256"}
_RECEIPT_FIELDS = {"attempt", "policy_version", "status", "outcome", "scope", "request_sha256"}
_STAGE_FIELDS = {"receipt", "executed_steps", "executed_transitions"}
_POLICY_INSTANCE = "policy_instance_sha256"
STAGE_MEASUREMENT = "executed-stage"


def valid_version(value):
    return isinstance(value, str) and _VERSION.fullmatch(value) is not None


def valid_attempt(value):
    return isinstance(value, str) and _ATTEMPT.fullmatch(value) is not None


def valid_failure_code(value):
    return isinstance(value, str) and _FAILURE_CODE.fullmatch(value) is not None


class ToolProtocolError(RuntimeError):
    """A callback did not provide the agreed observation or execution evidence."""


def _require(condition, message):
    if not condition:
        raise ToolProtocolError(message)


def _shape(value, fields):
    return isinstance(value, dict) and value.keys() == fields


def request_identity(payload, context):
    request = canonical_decimal_json(["rtm/hypothesis-request/1", payload, context])
    return sha256(request.encode()).hexdigest()


def execution_receipt_binding(query, scope):
    if not _shape(query, _REQUEST_FIELDS) or not isinstance(scope, str) or not _SCOPE.fullmatch(scope):
        raise ValueError("Expected a schema forecast request and evidence scope.")
    return {"scope": scope, "request_sha256": request_identity(query["payload"], query["context"])}


def valid_execution_receipt(receipt):
    return ((_shape(receipt, _RECEIPT_FIELDS) or _shape(receipt, _RECEIPT_FIELDS | {"failure_code"}))
            and receipt["status"] == "completed"
            and valid_attempt(receipt["attempt"]) and valid_attempt(receipt["request_sha256"])
            and valid_version(receipt["policy_version"])
            and isinstance(receipt["scope"], str) and _SCOPE.fullmatch(receipt["scope"]) is not None
            and type(receipt["outcome"]) is int and receipt["outcome"] in (0, 1)
            and ("failure_code" not in receipt or receipt["outcome"] == 1 and valid_failure_code(receipt["failure_code"])))


def valid_measurement_reading(reading, point):
    return (_shape(reading, {"point", "policy_version", "value"}) and type(reading["point"]) is int
            and reading["point"] == point and valid_version(reading["policy_version"])
            and type(reading["value"]) is int and abs(reading["value"]) <= 2**53 - 1)


def valid_stage_projection(settings):
    return (_shape(settings, {"stage", "projection"}) and valid_version(settings["stage"])
            and settings["projection"] in ("before", "after", "changed"))


def _stage_envelope(reading, fields):
    signed = fields | {"signature"}
    return (_shape(reading, fields) or _shape(reading, signed)
            or (_shape(reading, signed | {_POLICY_INSTANCE}) and valid_attempt(reading[_POLICY_INSTANCE])))


def valid_stage_reading(reading, point):
    if (not _stage_envelope(reading, {"point", *_STAGE_FIELDS})
            or type(reading["point"]) is not int or reading["point"] != point
            or not valid_execution_receipt(reading["receipt"]) or reading["receipt"]["outcome"] != 0):
        return False
    if "signature" in reading and (not isinstance(reading["signature"], str) or not _SIGNATURE.fullmatch(reading["signature"])):
        return False
    steps, transitions = reading["executed_steps"], reading["executed_transitions"]
    if (not isinstance(steps, list) or len(steps) > 8 or not all(map(valid_version, steps))
            or len(set(steps)) != len(steps) or not isinstance(transitions, list) or len(transitions) != len(steps)):
        return False
    previous = None
    for step, transition in zip(steps, transitions, strict=True):
        if not isinstance(transition, list) or len(transition) != 3:
            return False
        stage, before, after = transition
        if (stage != step or type(before) is not int or type(after) is not int or before not in (0, 1) or after not in (0, 1)
                or (previous is not None and before != previous)):
            return False
        previous = after
    return True


def stage_signature_payload(packet, plan_sha256):
    """Return the bytes a provider signs for one planned diagnostic."""
    payload = ["rtm/provider-stage-diagnostic/1", plan_sha256, packet["receipt"],
               packet["executed_steps"], packet["executed_transitions"]]
    if _POLICY_INSTANCE in packet:
        payload[0] = "rtm/provider-stage-diagnostic/2"
        payload.append(packet[_POLICY_INSTANCE])
    return canonical_decimal_json(payload).encode("ascii")


def verify_stage_signatures(readings, plan_sha256, public_key):
    """Verify every reading against the manifest key before projecting its values."""
    if public_key is None:
        _require(all("signature" not in reading for reading in readings),
                 "This diagnostic has no registered provider signing key.")
        return
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key))
    for reading in readings:
        _require("signature" in reading, "This diagnostic requires a provider signature.")
        try:
            key.verify(bytes.fromhex(reading["signature"]), stage_signature_payload(reading, plan_sha256))
        except InvalidSignature as exc:
            raise ToolProtocolError("The provider signature does not match this diagnostic and plan.") from exc


def stage_receipt(reading, point, policy_version, *, scope, request_sha256):
    """Check a completed diagnostic against the registered request and policy."""
    _require(valid_stage_reading(reading, point), "The provider did not confirm a continuous diagnostic execution.")
    receipt = reading["receipt"]
    _require(receipt["scope"] == scope and receipt["request_sha256"] == request_sha256
             and receipt["policy_version"] == policy_version, "The diagnostic receipt does not match the approved scope, request and version.")
    return receipt


def stage_measurement_value(reading, point, policy_version, *, scope, request_sha256, settings):
    """Project a validated diagnostic using the server's registered request and stage."""
    stage_receipt(reading, point, policy_version, scope=scope, request_sha256=request_sha256)
    for stage, before, after in reading["executed_transitions"]:
        if stage == settings["stage"]:
            return {"before": before, "after": after, "changed": before ^ after}[settings["projection"]]
    raise ToolProtocolError("The approved stage did not execute in the diagnostic.")


def collect_versioned_measurement(ticket, *, read):
    """Collect one approved instrument without combining different policy versions.

    `read(instrument, point)` returns a versioned value or a receipt-bound stage
    reading. A conflict discards all earlier reads.
    """
    if not _shape(ticket, {"revision", "plan", "policy_version"}) or not valid_version(ticket["policy_version"]):
        raise ValueError("Expected an instrument ticket bound to a tool policy version.")
    plan = ticket["plan"]
    if (not isinstance(plan, dict) or plan.get("sample_format") not in ("versioned", STAGE_MEASUREMENT)
            or type(plan.get("point_count")) is not int or not 1 <= plan["point_count"] <= 128
            or not isinstance(plan.get("instrument"), str) or not valid_attempt(plan.get("plan_sha256"))):
        raise ValueError("Expected an approved versioned measurement plan.")
    version = ticket["policy_version"]
    stage_readings = plan["sample_format"] == STAGE_MEASUREMENT
    validate = valid_stage_reading if stage_readings else valid_measurement_reading
    readings = []
    for point in range(plan["point_count"]):
        reading = read(plan["instrument"], point)
        if _shape(reading, {"point", "policy_version", "status"}) and reading["status"] == "policy_changed":
            _require(type(reading["point"]) is int and reading["point"] == point
                     and valid_version(reading["policy_version"]) and reading["policy_version"] != version,
                     "The provider did not confirm the point and changed policy for this reading.")
            return {"status": "policy_changed", "policy_version": reading["policy_version"]}
        _require(validate(reading, point), "The provider did not confirm the point and policy for this reading.")
        observed = reading["receipt"]["policy_version"] if stage_readings else reading["policy_version"]
        if observed != version:
            return {"status": "policy_changed", "policy_version": observed}
        if stage_readings and plan.get("stage_signature_required"):
            _require("signature" in reading, "This diagnostic requires a provider signature.")
        readings.append(deepcopy(reading) if stage_readings else reading.copy())
    field = "stage_readings" if stage_readings else "readings"
    return {"status": "completed", "policy_version": version, "instrument": plan["instrument"],
            "plan_sha256": plan["plan_sha256"], field: readings}


def _execution_evidence(result, version, attempt, binding):
    common = {"attempt", "policy_version", "status"}
    _require(isinstance(result, dict), "The provider did not confirm the result of execution.")
    if result.get("status") == "policy_changed":
        _require(_shape(result, common) and result["attempt"] == attempt
                 and valid_version(result["policy_version"]) and result["policy_version"] != version,
                 "The provider did not confirm a pre-execution policy conflict.")
    elif binding is None:
        _require(_shape(result, common | {"outcome"}) and result["status"] == "completed"
                 and result["attempt"] == attempt and result["policy_version"] == version
                 and type(result["outcome"]) is int and result["outcome"] in (0, 1),
                 "The provider did not confirm execution under the forecast policy version.")
    else:
        _require(valid_execution_receipt(result) and result["attempt"] == attempt
                 and result["policy_version"] == version and all(result[key] == value for key, value in binding.items()),
                 "The provider did not confirm execution of this request under the forecast scope and policy.")
    return result.copy()


def recover_versioned(attempt, policy_version, *, lookup, query=None, evidence_scope=None):
    """Resolve a possibly executed attempt using only the provider's read-only lookup."""
    if not valid_attempt(attempt) or not valid_version(policy_version):
        raise ValueError("Expected an attempt ID and an opaque tool policy version.")
    binding = None if query is None and evidence_scope is None else execution_receipt_binding(query, evidence_scope)
    result = lookup(attempt)
    if result is None:
        return {"attempt": attempt, "status": "unverified"}
    return _execution_evidence(result, policy_version, attempt, binding)


def recover_executed_stage(attempt, policy_version, point, instrument, *, lookup, query, evidence_scope):
    """Read a binary stage from a trusted provider's successful diagnostic execution.

    The caller supplies the approved diagnostic request for this measurement point.
    The provider returns the completed receipt and the stages executed for that attempt.
    """
    if (not valid_attempt(attempt) or not valid_version(policy_version) or not valid_version(instrument)
            or type(point) is not int or not 0 <= point < 128):
        raise ValueError("Expected an approved point, instrument, attempt and policy version.")
    binding = execution_receipt_binding(query, evidence_scope)
    packet = lookup(attempt)
    _require(_shape(packet, {"receipt", "executed_steps"}), "The provider did not return completed stage evidence.")
    receipt = _execution_evidence(packet["receipt"], policy_version, attempt, binding)
    _require(receipt["status"] == "completed" and receipt["outcome"] == 0,
             "The provider did not confirm successful completion of the diagnostic execution.")
    steps = packet["executed_steps"]
    _require(isinstance(steps, list) and all(valid_version(step) for step in steps) and len(set(steps)) == len(steps),
             "The provider did not confirm a distinct list of executed stages.")
    return {"point": point, "policy_version": policy_version, "value": int(instrument in steps)}


def recover_stage_transitions(attempt, policy_version, point, *, lookup, query, evidence_scope):
    """Recover an approved diagnostic's complete transition chain without re-execution."""
    if not valid_attempt(attempt) or not valid_version(policy_version) or type(point) is not int or not 0 <= point < 128:
        raise ValueError("Expected an approved point, attempt and policy version.")
    binding = execution_receipt_binding(query, evidence_scope)
    packet = lookup(attempt)
    _require(_stage_envelope(packet, _STAGE_FIELDS),
             "The provider did not return completed stage evidence.")
    reading = {"point": point, **packet}
    _require(valid_stage_reading(reading, point), "The provider did not confirm a continuous diagnostic execution.")
    _execution_evidence(reading["receipt"], policy_version, attempt, binding)
    return deepcopy(reading)


def execute_versioned(query, attempt, *, snapshot, forecast, execute, evidence_scope=None):
    """Run a single attempt with an integrator's versioned provider callbacks.

    `snapshot(query)` reads the measurements and policy version atomically.
    `forecast(envelope)` calls the scope's executor-only conditional forecast.
    `execute(query, policy_version, attempt)` must apply the version as a
    precondition in the provider's execution transaction. It echoes the attempt
    and confirmed execution version, or returns a definitive pre-execution
    conflict. With an evidence scope the provider must also echo the scope and
    executed request identity in its completed receipt. Transport failures
    propagate because execution may have occurred.
    """
    if not valid_attempt(attempt) or not _shape(query, _REQUEST_FIELDS):
        raise ValueError("Expected an attempt ID and a schema forecast request.")
    query = deepcopy(query)
    binding = None if evidence_scope is None else execution_receipt_binding(query, evidence_scope)
    state = snapshot(deepcopy(query))
    _require(_shape(state, {"policy_version", "measurements"})
             and valid_version(state["policy_version"]) and isinstance(state["measurements"], dict),
             "The provider did not return a versioned measurement snapshot.")
    version = state["policy_version"]
    decision = forecast({"forecast": {**deepcopy(query), "measurements": deepcopy(state["measurements"])},
                         "policy_version": version, "attempt": attempt})
    _require(isinstance(decision, dict), "The conditional forecast did not return a decision.")
    status = decision.get("status")
    decision_fields = {"status", "revision", "attempt", "policy_version"}
    if status in ("predicted", "tentative", "certified"):
        probability = decision.get("probability")
        _require(type(probability) in (int, float) and 0 <= probability <= 1,
                 "The conditional forecast returned an invalid probability.")
        decision_fields.add("probability")
    else:
        _require(status == "abstained", "The conditional forecast returned an unknown status.")
    _require(_shape(decision, decision_fields) and decision["attempt"] == attempt and decision["policy_version"] == version
             and type(decision["revision"]) is int and decision["revision"] >= 0,
             "The forecast is not tied to this attempt and policy version.")
    decision = decision.copy()

    result = _execution_evidence(execute(deepcopy(query), version, attempt), version, attempt, binding)
    if result["status"] == "policy_changed":
        return result
    return {**result, "forecast": decision}
