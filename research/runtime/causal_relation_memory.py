from dataclasses import dataclass

from learned_relation_proposals import consistent_hypotheses
from structured_causal_discovery import choose_probe, compatible


@dataclass(frozen=True)
class RelationRow:
    rule: tuple
    counts: tuple

    def point(self, inputs):
        first, second = (inputs[index] for index in self.rule[1])
        positive, total = self.counts[2 * first + second]
        if total == 0:
            return None
        return first, second, 0.125 + 0.75 * positive / total


class CausalRelationMemory:
    """A learned proposal, a revision ledger for tool evidence, and a guarded relation row."""

    def __init__(self, observed, propose):
        self.observed = tuple(observed)
        self.competitors = tuple(consistent_hypotheses(self.observed))
        proposed = set(propose(self.observed))
        self.proposals = tuple(rule for rule in self.competitors if rule in proposed)
        self.probes = {}
        self.journal = []

    def apply(self, bits, before, after):
        if len(bits) != len(self.observed[0][0]) or any(bit not in (0, 1) for bit in bits):
            raise ValueError("invalid probe input")
        if before != self.probes.get(bits) or after not in (0, 1, None) or before == after:
            raise ValueError("invalid probe revision")
        if after is None:
            del self.probes[bits]
        else:
            self.probes[bits] = after
        self.journal.append((bits, before, after))

    def record(self, bits, outcome):
        before = self.probes.get(bits)
        if before != outcome:
            self.apply(bits, before, outcome)

    def retract(self):
        for bits, outcome in tuple(self.probes.items()):
            self.apply(bits, outcome, None)

    def surviving(self):
        return tuple(rule for rule in self.competitors if compatible(rule, self.probes.items()))

    def confirm(self, observe, allowed, limit, *, prior=None):
        checks = []
        for _ in range(limit):
            candidates = [rule for rule in self.proposals if compatible(rule, self.probes.items())]
            chosen = choose_probe(candidates, self.observed, allowed, prior=prior)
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
