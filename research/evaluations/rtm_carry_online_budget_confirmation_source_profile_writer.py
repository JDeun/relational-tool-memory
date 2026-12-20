"""Factorial source balancing for the frozen binding memory."""

from collections import Counter, defaultdict
from fractions import Fraction

import rtm_carry_online_budget_confirmation_source_binding_channels as binding
import torch

from rtm_model.memory import RelationMemory

MODES = ("raw", "weight", "pair", "both")


def _groups(rows):
    grouped = defaultdict(list)
    identities = set()
    for row in rows:
        if row.identity in identities:
            raise ValueError("Duplicate observation identity")
        identities.add(row.identity)
        grouped[row.group].append(row)
    return grouped


def _profile(records):
    """Return an observable stratum and exact response histogram, or no match."""
    capability = records[0].descriptor[:4].index(1)
    base = binding.descriptor(capability, 0)
    other = binding.descriptor(capability, 1)
    coverage = {row.descriptor for row in records}
    initial = {row.rejected for row in records if row.descriptor == base}
    if not coverage <= {base, other} or len(initial) != 1:
        return None
    stratum = (tuple(sorted(coverage)), initial.pop())
    histogram = Counter((row.descriptor, row.rejected) for row in records)
    profile = tuple(
        (key, Fraction(n, len(records))) for key, n in sorted(histogram.items())
    )
    return stratum, profile


def counts(rows):
    """Independent complete sources by (context-0 outcome, context-1 outcome)."""
    result = torch.zeros((2, 2), dtype=torch.int64)
    for records in _groups(rows).values():
        summary = _profile(records)
        if summary is None:
            continue
        (coverage, initial), _ = summary
        final = {row.rejected for row in records if row.descriptor[4] == 1}
        if len(coverage) == 2 and len(final) == 1:
            result[initial, final.pop()] += 1
    return result


class ProfileMemory(RelationMemory):
    """Keep raw observations and IDs, changing only the two writer inputs."""

    def __init__(self, mode="raw"):
        if mode not in MODES:
            raise ValueError("Unknown source balancing mode")
        super().__init__()
        self.mode = mode

    def observation_batch(self, observations):
        if self.mode not in MODES:
            raise ValueError("Unknown source balancing mode")
        batch = super().observation_batch(observations)
        if self.mode == "raw":
            return batch
        rows, descriptors, outcomes, mass, group_ids = batch
        grouped = _groups(rows)
        strata, aliases, representative = {}, {}, {}
        for index, name in enumerate(sorted(grouped)):
            summary = _profile(grouped[name])
            if summary is None:
                aliases[name] = index
                continue
            strata[name], profile = summary
            aliases[name] = representative.setdefault(profile, index)
        if self.mode in ("weight", "both"):
            sizes = Counter(strata.values())
            divisors = [
                sizes[strata[row.group]] if row.group in strata else 1 for row in rows
            ]
            mass = mass / mass.new_tensor([divisors])
        if self.mode in ("pair", "both"):
            group_ids = group_ids.new_tensor([[aliases[row.group] for row in rows]])
        return rows, descriptors, outcomes, mass, group_ids


@torch.no_grad()
def read(data, seed_index, mode, records, queries):
    """Replay a batch of equally sized ledgers with the original grouped weights."""
    if (
        not len(records)
        or len(records) != len(queries)
        or len({len(rows) for rows in records}) != 1
    ):
        raise ValueError("Expected aligned queries and equal-length ledgers")
    frozen = binding.load(data, seed_index)
    with torch.random.fork_rng(devices=[]):
        model = ProfileMemory(mode).double().eval().requires_grad_(False)
    model.load_state_dict(frozen.state_dict(), strict=True)
    return binding._read(model, records, queries, require_support=True)
