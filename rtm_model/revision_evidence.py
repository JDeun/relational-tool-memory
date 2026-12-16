"""Verify scoped version-pair observations and current parser witnesses."""

from hashlib import sha256

from rtm_service.ledger import ServiceError, canonical
from rtm_service.memory import identifier, require, shape
from rtm_service.versioned_execution import (
    ToolProtocolError,
    stage_receipt,
    valid_attempt,
    verify_stage_signatures,
)

from .revision_memory import PROFILES


APPROVAL = tuple(f"approval-{profile}" for profile in range(PROFILES))
PARSER = tuple(f"parser-{profile}" for profile in range(PROFILES))
PAIR_EVENTS = frozenset(("record_revision_pair", "retract_revision_pair"))
PAIR_LIMIT = 128


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def revision_read_identity(plan, version, instance, nonce, route, target):
    return digest(["rtm/paired-revision-read/1", plan, version, instance, nonce, route, target])


def trace_values(packet, scope, plan, key, version, instance, nonce, route, target):
    proof = revision_read_identity(plan, version, instance, nonce, route, target)
    receipt = stage_receipt(packet, route, version, scope=scope, request_sha256=proof)
    if packet.get("policy_instance_sha256") != instance:
        raise ToolProtocolError("The diagnostic must identify the approved policy instance.")
    verify_stage_signatures((packet,), plan, key)
    values = {stage: after for stage, _, after in packet["executed_transitions"]}
    prefix = APPROVAL if target is None else (*APPROVAL, "dispatch")
    profiles = tuple(profile for profile, stage in enumerate(PARSER) if stage in values)
    allowed = profiles == tuple(range(PROFILES)) if target is None else target not in profiles
    if (not allowed or tuple(values) != (*prefix, *(PARSER[profile] for profile in profiles))
            or packet["executed_transitions"][0][1] != 0):
        raise ToolProtocolError("The provider did not complete the approved approval and parser stages.")
    gate = sum(values[stage] << i for i, stage in enumerate(APPROVAL))
    known = sum(1 << profile for profile in profiles)
    seen = sum(values[PARSER[profile]] << profile for profile in profiles)
    return gate, values.get("dispatch"), (known, seen), receipt["attempt"]


class RevisionEvidence:
    def __init__(self, scope, schema_digest, profiles, settings, weights):
        shape(settings, ("points", "providers", "weights_sha256", "reuse_prefix") if "reuse_prefix" in settings
              else ("points", "providers", "weights_sha256"))
        providers = settings["providers"]
        self.reuse_prefix = settings.get("reuse_prefix", False)
        require(type(self.reuse_prefix) is bool, "Expected a Boolean paired revision prefix setting.")
        require(isinstance(providers, dict) and 1 <= len(providers) <= 8, "Expected approved revision providers.")
        for name, key in providers.items():
            identifier(name)
            require(valid_attempt(key), "Expected a registered revision provider signing key.")
        require(len(set(providers.values())) == len(providers), "Revision providers must have distinct signing keys.")
        require(settings["weights_sha256"] == weights.digest, "The revision weights do not match the manifest digest.")
        require(len(profiles) == PROFILES and len(set(profiles)) == PROFILES, "Expected four distinct approved parser profiles.")
        binding = ["rtm/paired-revision/1", scope, schema_digest, profiles, providers, weights.digest]
        if self.reuse_prefix:
            binding.append("reuse-prefix")
        self.plan = digest(binding)
        self.scope, self.profiles, self.providers, self.weights = scope, tuple(profiles), dict(providers), weights

    def key(self, source):
        if source not in self.providers:
            raise ServiceError(409, "revision_provider_conflict", "This provider is not approved for revision evidence.")
        return self.providers[source]

    def _read(self, packets, source, version, instance, nonce, target):
        require(isinstance(packets, list) and len(packets) == 2, "Expected one signed diagnostic per approved route.")
        key = self.key(source)
        try:
            return [trace_values(packet, self.scope, self.plan, key, version, instance, nonce, route, target)
                    for route, packet in enumerate(packets)]
        except ToolProtocolError as exc:
            raise ServiceError(409, "revision_receipt_conflict", str(exc)) from exc

    def apply(self, records, versions, event):
        if len(versions) < 2:
            raise ServiceError(409, "revision_predecessor_required", "An approved preceding policy version is required.")
        instance = event["instance"]
        current = records.get(instance)
        previous = None if current is None else current["event"]
        if previous != event["replaces"] or (current is not None and current["source"] != event["source"]):
            raise ServiceError(409, "revision_evidence_conflict", "The revision evidence no longer matches its previous record.")
        record = {"event": event["event_id"], "source": event["source"], "evidence": None}
        if event["type"] == "retract_revision_pair":
            if current is None or current["evidence"] is None:
                raise ServiceError(409, "revision_evidence_missing", "There is no active version pair to retract.")
        else:
            if current is None and len(records) >= PAIR_LIMIT:
                raise ServiceError(409, "revision_evidence_limit", "This policy version has reached its registered pair capacity.")
            before, after = (self._read(event[side], event["source"], version, instance, event["event_id"], None)
                             for side, version in zip(("before", "after"), versions[-2:], strict=True))
            gate = before[0][0]
            if (not gate or any(row[0] != gate for row in before + after)
                    or len({row[3] for row in before + after}) != 4):
                raise ServiceError(409, "revision_pair_conflict", "The policy versions must witness the same approval state and distinct reads.")
            record["evidence"] = [gate, [row[2][1] for row in before], [row[2][1] for row in after]]
        records[instance] = record

    def forecast(self, reader, records, version, query, identity):
        if identity not in self.profiles:
            raise ServiceError(422, "revision_profile_unavailable", "The request does not match an approved parser profile.")
        if query["instance"] in records:
            raise ServiceError(409, "revision_instance_conflict", "Use a separate policy instance for the forecast.")
        target = self.profiles.index(identity)
        first, second = self._read(query["current"], query["source"], version, query["instance"], query["attempt"], target)
        gate, route = first[:2]
        if second[:2] != (gate, route) or first[3] == second[3]:
            raise ServiceError(409, "revision_current_conflict", "Both reads must agree on approval and execution route.")
        if not gate & (1 << target):
            return None
        evidence = [record["evidence"] for record in records.values() if record["evidence"] is not None]
        decode = reader.decode_revision_prefix_forecast if self.reuse_prefix else reader.decode_joint_hypothesis_forecast
        return self.weights.forecast(decode, evidence, gate, route, target, (first[2], second[2]))
