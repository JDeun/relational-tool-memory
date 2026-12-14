"""Pair a scoped RTM forecast with a tool's own atomic version precondition."""

from copy import deepcopy
import re


_VERSION = re.compile(r"[A-Za-z0-9._~-]{1,128}")
_ATTEMPT = re.compile(r"[0-9a-f]{64}")
_REQUEST_FIELDS = {"payload", "context", "schema_sha256"}


def valid_version(value):
    return isinstance(value, str) and _VERSION.fullmatch(value) is not None


def valid_attempt(value):
    return isinstance(value, str) and _ATTEMPT.fullmatch(value) is not None


class ToolProtocolError(RuntimeError):
    """A callback did not provide the agreed observation or execution evidence."""


def _require(condition, message):
    if not condition:
        raise ToolProtocolError(message)


def _shape(value, fields):
    return isinstance(value, dict) and value.keys() == fields


def _execution_evidence(result, version, attempt):
    common = {"attempt", "policy_version", "status"}
    _require(isinstance(result, dict), "The provider did not confirm the result of execution.")
    if result.get("status") == "policy_changed":
        _require(_shape(result, common) and result["attempt"] == attempt
                 and valid_version(result["policy_version"]) and result["policy_version"] != version,
                 "The provider did not confirm a pre-execution policy conflict.")
    else:
        _require(_shape(result, common | {"outcome"}) and result["status"] == "completed"
                 and result["attempt"] == attempt and result["policy_version"] == version
                 and type(result["outcome"]) is int and result["outcome"] in (0, 1),
                 "The provider did not confirm execution under the forecast policy version.")
    return result.copy()


def recover_versioned(attempt, policy_version, *, lookup):
    """Resolve a possibly executed attempt using only the provider's read-only lookup."""
    if not valid_attempt(attempt) or not valid_version(policy_version):
        raise ValueError("Expected an attempt ID and an opaque tool policy version.")
    result = lookup(attempt)
    if result is None:
        return {"attempt": attempt, "status": "unverified"}
    return _execution_evidence(result, policy_version, attempt)


def execute_versioned(query, attempt, *, snapshot, forecast, execute):
    """Run a single attempt with an integrator's versioned provider callbacks.

    `snapshot(query)` reads the measurements and policy version atomically.
    `forecast(envelope)` calls the scope's executor-only conditional forecast.
    `execute(query, policy_version, attempt)` must apply the version as a
    precondition in the provider's execution transaction. It echoes the attempt
    and confirmed execution version, or returns a definitive pre-execution
    conflict. Transport failures propagate because execution may have occurred.
    """
    if not valid_attempt(attempt) or not _shape(query, _REQUEST_FIELDS):
        raise ValueError("Expected an attempt ID and a schema forecast request.")
    query = deepcopy(query)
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

    result = _execution_evidence(execute(deepcopy(query), version, attempt), version, attempt)
    if result["status"] == "policy_changed":
        return result
    return {**result, "forecast": decision}
