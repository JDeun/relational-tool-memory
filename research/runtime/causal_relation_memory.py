from dataclasses import dataclass

from learned_relation_proposals import consistent_hypotheses
from structured_causal_discovery import choose_probe, compatible


@dataclass(frozen=True)
class RelationRow:
    rule: tuple
    counts: tuple

    def point(self, inputs):
        if any(index >= len(inputs) or inputs[index] not in (0, 1) for index in self.rule[1]):
            return None
        first, second = (inputs[index] for index in self.rule[1])
        positive, total = self.counts[2 * first + second]
        if total == 0:
            return None
        return first, second, 0.125 + 0.75 * positive / total


class CausalRelationMemory:
    """A learned proposal, a revision ledger for tool evidence, and a guarded relation row."""

    def __init__(self, observed, propose):
        self.observed = tuple((tuple(bits), outcome) for bits, outcome in observed)
        self.width = len(self.observed[0][0]) if self.observed else 0
        if any(len(bits) != self.width or any(bit not in (0, 1) for bit in bits) or outcome not in (0, 1)
               for bits, outcome in self.observed):
            raise ValueError("invalid observation")
        proposed = set(propose(self.observed)) if self.observed else set()
        self.competitors = tuple(consistent_hypotheses(self.observed)) if self.observed else ()
        self.proposals = tuple(rule for rule in self.competitors if rule in proposed)
        self.probes = {}
        self.journal = []

    def apply(self, bits, before, after):
        bits = tuple(bits)
        if not self.observed or len(bits) != self.width or any(bit not in (0, 1) for bit in bits):
            raise ValueError("invalid probe input")
        if before != self.probes.get(bits) or after not in (0, 1, None) or before == after:
            raise ValueError("invalid probe revision")
        if after is None:
            del self.probes[bits]
        else:
            self.probes[bits] = after
        self.journal.append((bits, before, after))

    def record(self, bits, outcome):
        if outcome not in (0, 1):
            raise ValueError("invalid probe outcome")
        bits = tuple(bits)
        before = self.probes.get(bits)
        if before != outcome:
            self.apply(bits, before, outcome)

    def retract(self):
        for bits, outcome in tuple(self.probes.items()):
            self.apply(bits, outcome, None)

    def surviving(self):
        return tuple(rule for rule in self.competitors if compatible(rule, self.probes.items()))

    def next_probe(self, allowed, *, prior=None):
        candidates = [rule for rule in self.proposals if compatible(rule, self.probes.items())]
        return choose_probe(candidates, self.observed, allowed, prior=prior)

    def confirm(self, observe, allowed, limit, *, prior=None):
        checks = []
        for _ in range(limit):
            chosen = self.next_probe(allowed, prior=prior)
            if chosen is None:
                break
            base, field, bits = chosen
            result = observe(bits)
            self.record(bits, result)
            checks.append((base, field, bits, result))
        return checks

    def read(self):
        survivors = self.surviving()
        if not self.probes or len(survivors) != 1 or survivors[0] not in self.proposals:
            return None
        rule = survivors[0]
        left, right = rule[1]
        counts = [[0, 0] for _ in range(4)]
        for bits, outcome in self.observed:
            cell = counts[2 * bits[left] + bits[right]]
            cell[0] += outcome
            cell[1] += 1
        return RelationRow(rule, tuple(map(tuple, counts)))
