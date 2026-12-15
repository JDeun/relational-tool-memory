"""Bind an approved schema and read-only measurements to learned relation descriptors."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations

from rtm_service.ledger import canonical
from rtm_service.versioned_execution import request_identity

from .discovery import GuardedTruthTable, required_presence
from .memory import CAPABILITIES


AUTOMATIC_INSTRUMENT = ("instrument", "*")


@dataclass(frozen=True)
class RelationProjection:
    capability: tuple
    input_state: tuple
    contexts: tuple

    @classmethod
    def load(cls, value):
        if (not isinstance(value, dict) or value.keys() != {"capability", "input", "contexts"}
                or not isinstance(value["contexts"], list) or len(value["contexts"]) != 2):
            raise ValueError("Expected a capability, an input bit and two relation contexts.")
        fields = (value["capability"], value["input"], *value["contexts"])
        if any(not isinstance(key, list) or not key or any(not isinstance(part, str) or not part for part in key)
               for key in fields):
            raise ValueError("Expected relation measurement paths.")
        keys = tuple(tuple(key) for key in fields)
        concrete = [key for key in keys if key != AUTOMATIC_INSTRUMENT]
        if AUTOMATIC_INSTRUMENT in keys[:2] or len(set(concrete)) != len(concrete):
            raise ValueError("Relation measurement paths must be distinct, except for the two automatic contexts.")
        return cls(keys[0], keys[1], keys[2:])

    @property
    def automatic(self):
        return bool(self.automatic_count)

    @property
    def automatic_count(self):
        return self.contexts.count(AUTOMATIC_INSTRUMENT)

    @property
    def digest(self):
        binding = ["rtm/relation-projection/1", self.capability, self.input_state, self.contexts]
        return sha256(canonical(binding).encode()).hexdigest()

    def validate(self, points, instruments):
        if any(required_presence(key) is not None for key in (self.capability, self.input_state, *self.contexts)):
            raise ValueError("Expected always-measured paths for learned relation projection.")
        measured = set(instruments)
        if self.automatic:
            if sum(key[0] == "instrument" for key in measured) < self.automatic_count or measured.intersection(self.contexts):
                raise ValueError("Automatic contexts require enough binary instrument candidates and no fixed instrument context.")
        elif not measured.intersection(self.contexts):
            raise ValueError("At least one relation context must be a registered instrument.")
        if self.capability in measured or self.input_state in measured:
            raise ValueError("Capability and input state must be available before reading instruments.")
        placeholder = dict.fromkeys(measured, 0)
        if self.automatic:
            placeholder[AUTOMATIC_INSTRUMENT] = 0
        if any(self.descriptor({**point, **placeholder}) is None for point in points):
            raise ValueError("Relation paths must measure valid capability and binary fields at every approved point.")

    def descriptor(self, fields, instruments=()):
        capability = fields.get(self.capability)
        resolved = iter(instruments)
        contexts = tuple(next(resolved, key) if key == AUTOMATIC_INSTRUMENT else key for key in self.contexts)
        bits = tuple(fields.get(key) for key in (*contexts, self.input_state))
        if (type(capability) is not int or not 0 <= capability < CAPABILITIES
                or any(type(bit) is not int or bit not in (0, 1) for bit in bits)):
            return None
        return (*(int(index == capability) for index in range(CAPABILITIES)), *bits)

    def guarded_rules(self, points, fields):
        if self.automatic_count == 2:
            for pair in combinations(sorted(binary_instruments(points, fields)), 2):
                for mask in range(1, 16):
                    yield GuardedTruthTable(self.input_state, pair, mask)


def binary_instruments(points, fields):
    return {field for field in fields if field[0] == "instrument"
            and all(point[field] in (0, 1) for point in points)}


def select_relation_instruments(rows, fields, count):
    if not rows or any(measured.keys() != fields for _, measured, _, _, _ in rows):
        return None
    binary = binary_instruments(tuple(measured for _, measured, _, _, _ in rows), fields)
    candidates = set()
    for first, second in combinations(rows, 2):
        left, measured, outcome, kind, source = first
        right, compared, result, other_kind, other_source = second
        if (left != right or outcome == result or source == other_source
                or "intervention" not in (kind, other_kind)):
            continue
        changed = {field for field in fields if measured[field] != compared[field]}
        if len(changed) == 1:
            candidates.update(changed & binary)
        if len(candidates) > count:
            return None
    return tuple(sorted(candidates)) if len(candidates) == count else None


def confirmation_candidates(points, measurements, evidence):
    """Find measured contrasts still missing an actual intervention at either end."""
    names = tuple(sorted(measurements))
    binary = {name for name, values in measurements.items() if set(values) <= {0, 1}}
    vectors = tuple(zip(*(measurements[name] for name in names), strict=True))
    observed = {}
    for _, event in evidence:
        group = observed.setdefault(points[event.point], {})
        vector = vectors[event.point]
        _, intervened = group.get(vector, (event.rejected, False))
        group[vector] = event.rejected, intervened or event.kind == "intervention"

    checked, pending = set(), {}
    for point, group in observed.items():
        for (left, (value, checked_left)), (right, (other, checked_right)) in combinations(group.items(), 2):
            if value == other:
                continue
            changed = [name for name, a, b in zip(names, left, right, strict=True) if a != b]
            if len(changed) != 1 or changed[0] not in binary:
                continue
            name, = changed
            if checked_left or checked_right:
                checked.add(name)
            else:
                for vector in (left, right):
                    pending.setdefault((point, vector), set()).add(name)
    candidates = []
    for index, key in enumerate(zip(points, vectors, strict=True)):
        if instruments := tuple(sorted(pending.get(key, set()) - checked)):
            candidates.append((index, instruments))
    return sorted(candidates, key=lambda candidate: (-len(candidate[1]), candidate[0]))


def supported_relation(rows, descriptor):
    capability = descriptor[:CAPABILITIES]
    same = [row for row in rows if row.descriptor[:CAPABILITIES] == capability]
    observations = {row.group for row in same if row.kind == "observation"}
    interventions = {row.group for row in same if row.kind == "intervention"}
    if ({row.rejected for row in same} != {0, 1} or not observations or not interventions
            or len(observations | interventions) < 2):
        return False
    groups = {(a, b): set() for a, b in ((0, 0), (0, 1), (1, 0), (1, 1))}
    for row in same:
        if row.descriptor[-1]:
            groups[row.descriptor[CAPABILITIES:CAPABILITIES + 2]].add(row.group)

    def independent(left, right):
        return bool(left and right and len(left | right) > 1)

    first = any(independent(groups[0, other], groups[1, other]) for other in (0, 1))
    second = any(independent(groups[other, 0], groups[other, 1]) for other in (0, 1))
    a, b = descriptor[CAPABILITIES:CAPABILITIES + 2]
    return (first or second) and (not a or first) and (not b or second)
