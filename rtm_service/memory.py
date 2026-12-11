import re

from causal_relation_memory import CausalRelationMemory

from .ledger import ServiceError


MAX_FIELDS = 12
MAX_ACTIVE = 2048
MAX_BATCH = 256
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")


def require(condition, message):
    if not condition:
        raise ServiceError(422, "invalid_input", message)


def identifier(value):
    require(isinstance(value, str) and IDENTIFIER.fullmatch(value), "Invalid identifier.")
    return value


def shape(value, keys):
    require(isinstance(value, dict) and value.keys() == set(keys), "Unexpected or missing fields.")


def text(value, limit=256):
    require(isinstance(value, str) and value.strip() and len(value) <= limit, "Invalid text value.")
    return value


def binary(value):
    require(type(value) is int and value in (0, 1), "Expected a binary value (0 or 1).")


def mapping(value, fields):
    require(isinstance(value, dict) and value and value.keys() <= set(fields), "Invalid evidence fields.")
    for bit in value.values():
        binary(bit)


def manifest(body):
    shape(body, ("fields", "probe_fields"))
    fields, probe_fields = body["fields"], body["probe_fields"]
    require(isinstance(fields, list) and 2 <= len(fields) <= MAX_FIELDS, "Expected 2 to 12 fields.")
    require(isinstance(probe_fields, list), "Expected a list of probe fields.")
    fields = [identifier(value) for value in fields]
    probe_fields = [identifier(value) for value in probe_fields]
    require(len(set(fields)) == len(fields) and len(set(probe_fields)) == len(probe_fields)
            and set(probe_fields) <= set(fields), "Fields must be unique and probe fields must be in the schema.")
    return fields, [field for field in fields if field in probe_fields]


def event_payload(event):
    kinds = {"observe": ("records",), "retract_observation": ("target", "source"),
             "instrument": ("field", "probeable", "measurements", "source"),
             "probe": ("values", "outcome", "source"), "correct_probe": ("target", "outcome", "source"),
             "retract_probe": ("target", "source")}
    require(isinstance(event, dict) and isinstance(event.get("type"), str) and event["type"] in kinds, "Unknown event type.")
    shape(event, ("event_id", "expected_revision", "type", *kinds[event["type"]]))
    identifier(event["event_id"])
    revision = event["expected_revision"]
    require(type(revision) is int and 0 <= revision < 2**63-1, "Invalid expected revision.")
    if "source" in event:
        text(event["source"])
    if "target" in event:
        identifier(event["target"])
    if "outcome" in event:
        binary(event["outcome"])
    return event


class MemoryEngine:
    def __init__(self, proposer, model):
        self.propose = proposer
        self.model = model

    def reconstruct(self, state):
        fields = state["fields"]
        observed = [(tuple(row["values"][field] for field in fields), row["outcome"])
                    for row in state["observations"].values() if len(row["values"]) == len(fields)]
        memory = CausalRelationMemory(observed, self.propose)
        if observed:
            for probe in state["probes"].values():
                memory.record(tuple(probe["values"][field] for field in fields), probe["outcome"])
        return memory

    @staticmethod
    def plan(memory, state):
        fields = state["fields"]
        allowed = [i for i, field in enumerate(fields) if field in state["probe_fields"]]
        chosen = memory.next_probe(allowed)
        if chosen is None:
            return None
        base, field, values = chosen
        return {"base": dict(zip(fields, base, strict=True)), "field": fields[field],
                "values": dict(zip(fields, values, strict=True))}

    @staticmethod
    def public_rule(rule, fields):
        return {"operation": rule[0], "fields": [fields[i] for i in rule[1]]}

    def describe(self, state):
        fields = state["fields"]
        memory = self.reconstruct(state)
        published = memory.read()
        return {"fields": fields, "probe_fields": state["probe_fields"], "observations": len(state["observations"]),
                "complete_observations": len(memory.observed), "probes": list(state["probes"]),
                "candidates": [self.public_rule(rule, fields) for rule in memory.surviving()],
                "confirmed": self.public_rule(published.rule, fields) if published else None}

    def forecast(self, state, values):
        fields = state["fields"]
        mapping(values, fields)
        row = self.reconstruct(state).read()
        if row is None:
            return {"status": "abstained", "reason": "unconfirmed_relation"}
        point = row.point(tuple(values.get(field) for field in fields))
        if point is None:
            return {"status": "abstained", "reason": "unsupported_input"}
        probability = self.model.forecast(point)
        return {"status": "predicted", "relation": self.public_rule(row.rule, fields), "probability": probability}

    def apply(self, state, event, revision):
        kind = event["type"]
        fields = state["fields"]
        observations, probes = state["observations"], state["probes"]
        if kind == "observe":
            batch = event["records"]
            require(isinstance(batch, list) and 0 < len(batch) <= MAX_BATCH, "Invalid observation batch size.")
            ids = set()
            for record in batch:
                shape(record, ("id", "values", "outcome", "source"))
                key = identifier(record["id"])
                require(key not in ids, "Duplicate observation ID in batch.")
                ids.add(key)
                mapping(record["values"], fields)
                binary(record["outcome"])
                text(record["source"])
            require(len(observations.keys() | ids) <= MAX_ACTIVE, "Active observation capacity reached.")
            for row in batch:
                observations[row["id"]] = row
        elif kind == "retract_observation":
            require(event["target"] in observations, "Unknown active observation.")
            del observations[event["target"]]
        elif kind == "instrument":
            name = identifier(event["field"])
            observed = event["measurements"]
            require(type(event["probeable"]) is bool, "Invalid probeable flag.")
            require(name not in fields and len(fields) < MAX_FIELDS, "Field exists or schema capacity reached.")
            require(isinstance(observed, dict) and observed and observed.keys() <= observations.keys(), "Unknown observation measurements.")
            for bit in observed.values():
                binary(bit)
            fields.append(name)
            if event["probeable"]:
                state["probe_fields"].append(name)
            for observation, bit in observed.items():
                observations[observation]["values"][name] = bit
            # A change in input coordinates requires new intervention evidence.
            probes.clear()
        elif kind == "probe":
            mapping(event["values"], fields)
            p = self.plan(self.reconstruct(state), state)
            require(p is not None and p["values"] == event["values"], "Probe does not match this revision's planned intervention.")
            probes[event["event_id"]] = {"values": event["values"], "outcome": event["outcome"],
                                         "source": event["source"], "basis_revision": revision, "plan": p}
        else:
            key = event["target"]
            require(key in probes, "Unknown active probe.")
            if kind == "retract_probe":
                del probes[key]
            else:
                probes[key].update(outcome=event["outcome"], source=event["source"])
