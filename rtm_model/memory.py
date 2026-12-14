from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn


FEATURES = 7
CAPABILITIES = 4
WIDTH = 32
SLOTS = 8


@dataclass(frozen=True)
class Observation:
    identity: str
    group: str
    descriptor: tuple[int, ...]
    rejected: int
    kind: str = "observation"

    def __post_init__(self):
        check_descriptor(self.descriptor)
        if (not isinstance(self.identity, str) or not self.identity or not isinstance(self.group, str) or not self.group
                or type(self.rejected) is not int or self.rejected not in (0, 1)
                or self.kind not in ("observation", "intervention")):
            raise ValueError("Expected an observation identity, source group and binary tool result.")


def check_descriptor(descriptor):
    if (type(descriptor) is not tuple or len(descriptor) != FEATURES
            or any(type(value) is not int or value not in (0, 1) for value in descriptor)
            or sum(descriptor[:CAPABILITIES]) != 1):
        raise ValueError("Expected one capability, two context bits and one input measurement.")


class State(NamedTuple):
    descriptors: torch.Tensor
    weights: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    relations: torch.Tensor
    contrasts: torch.Tensor


class RelationMemory(nn.Module):
    """Write two complementary memories before any query is known."""

    def __init__(self, *, relational=True, directional=False):
        super().__init__()
        self.relational = relational
        self.directional = directional
        self.key = nn.Linear(FEATURES, 16)
        self.experience = nn.Sequential(nn.Linear(FEATURES + 1, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        pair_width = (3 if directional else 2) * FEATURES + 2
        self.write = nn.Sequential(nn.Linear(pair_width, WIDTH * 2), nn.GELU(), nn.Linear(WIDTH * 2, SLOTS + WIDTH))
        self.select = nn.Linear(FEATURES, SLOTS)
        self.read = nn.Sequential(nn.Linear(FEATURES + 2 * WIDTH, WIDTH * 2), nn.GELU(),
                                  nn.Linear(WIDTH * 2, WIDTH), nn.GELU(), nn.Linear(WIDTH, 1))
        self._events = {}
        self._revision = 0
        for name in State._fields:
            self.register_buffer(f"_state_{name}", None, persistent=False)

    @property
    def revision(self):
        return self._revision

    @property
    def observations(self):
        return tuple(self._events.values())

    def restore(self, observations, revision):
        if type(revision) is not int or revision < 0:
            raise ValueError("Invalid memory revision.")
        self.replace_observations(observations)
        self._revision = revision

    def write_state(self, descriptors, outcomes, mass, groups):
        keys = self.key(descriptors).tanh()
        values = self.experience(torch.cat((descriptors, outcomes.unsqueeze(-1)), dim=-1))
        i, j = torch.triu_indices(descriptors.shape[1], descriptors.shape[1], 1, device=descriptors.device)
        first, second = descriptors[:, i], descriptors[:, j]
        change = first - second
        delta = change.abs()
        between_groups = groups[:, i] != groups[:, j]
        eligible = ((delta[..., :CAPABILITIES].sum(-1) == 0) & between_groups
                    & (first[..., -1] == 1) & (second[..., -1] == 1)
                    & (delta[..., CAPABILITIES:CAPABILITIES+2].sum(-1) == 1))
        pair_mass = mass[:, i] * mass[:, j] * eligible
        contrasts = ((delta[..., CAPABILITIES:CAPABILITIES+2] * pair_mass.unsqueeze(-1)).sum(dim=1) > 0)
        if self.relational:
            total = outcomes[:, i] + outcomes[:, j]
            difference = (outcomes[:, i] - outcomes[:, j]).unsqueeze(-1)
            parts = (first + second, delta, total.unsqueeze(-1), difference.abs())
            if self.directional:
                parts += (change * difference,)
            pair = torch.cat(parts, dim=-1)
            addresses, content = self.write(pair).split((SLOTS, WIDTH), dim=-1)
            amounts = addresses.softmax(dim=-1) * pair_mass.unsqueeze(-1)
            relations = amounts.transpose(1, 2) @ content / (amounts.sum(dim=1).unsqueeze(-1) + 0.05)
        else:
            relations = descriptors.new_zeros((len(descriptors), SLOTS, WIDTH))
        return State(descriptors, mass, keys, values, relations, contrasts)

    def read_state(self, state, query):
        affinity = self.key(query).tanh() @ state.keys.transpose(-1, -2) / 4
        affinity = affinity + 3 * (query[..., :CAPABILITIES] @ state.descriptors[..., :CAPABILITIES].transpose(-1, -2))
        weights = affinity.exp() * state.weights.unsqueeze(1)
        experience = weights @ state.values / (weights.sum(-1, keepdim=True) + 0.05)
        relations = self.select(query).softmax(dim=-1) @ state.relations
        return self.read(torch.cat((query, experience, relations), dim=-1)).squeeze(-1)

    def supported(self, state, queries):
        same = queries[..., :CAPABILITIES] @ state.descriptors[..., :CAPABILITIES].transpose(-1, -2)
        available = (same.bool() & (state.weights > 0).unsqueeze(1)).any(dim=-1)
        needs_contrast = queries[..., CAPABILITIES:CAPABILITIES+2].bool()
        return available & (~needs_contrast | state.contrasts.unsqueeze(1)).all(dim=-1)

    def forward(self, descriptors, outcomes, mass, groups, queries):
        return self.read_state(self.write_state(descriptors, outcomes, mass, groups), queries)

    @torch.no_grad()
    def replace_observations(self, observations):
        rows = sorted(observations, key=lambda record: record.identity)
        if len({row.identity for row in rows}) != len(rows):
            raise ValueError("An observation identity may appear only once in a revision.")
        if len(rows) > 256:
            raise ValueError("The relation memory supports up to 256 active observations.")
        reference = self.key.weight
        groups = {name: i for i, name in enumerate(sorted({row.group for row in rows}))}
        group_sizes = Counter(row.group for row in rows)
        descriptors = reference.new_tensor([row.descriptor for row in rows]).reshape(1, -1, FEATURES)
        outcomes = reference.new_tensor([[row.rejected for row in rows]])
        mass = reference.new_tensor([[1 / group_sizes[row.group] for row in rows]])
        group_tensor = torch.tensor([[groups[row.group] for row in rows]], dtype=torch.long, device=reference.device)
        state = self.write_state(descriptors, outcomes, mass, group_tensor)
        for name, tensor in zip(State._fields, state, strict=True):
            setattr(self, f"_state_{name}", tensor)
        self._events = {row.identity: row for row in rows}
        self._revision += 1

    def observe(self, observation):
        existing = self._events.get(observation.identity)
        if existing == observation:
            return self._revision
        if existing is not None:
            raise ValueError("Use correct to change an observation.")
        self.replace_observations((*self._events.values(), observation))
        return self._revision

    def correct(self, observation):
        if observation.identity not in self._events:
            raise KeyError(observation.identity)
        existing = self._events[observation.identity]
        if existing.kind != observation.kind:
            raise ValueError("A correction must preserve the type of evidence.")
        if existing == observation:
            return self._revision
        corrected = {**self._events, observation.identity: observation}
        self.replace_observations(corrected.values())
        return self._revision

    def retract(self, identity):
        if identity not in self._events:
            raise KeyError(identity)
        self.replace_observations(row for key, row in self._events.items() if key != identity)
        return self._revision

    def scores(self, descriptors):
        descriptors = tuple(descriptors)
        for descriptor in descriptors:
            check_descriptor(descriptor)
        query = self.key.weight.new_tensor(descriptors).reshape(1, -1, FEATURES)
        if self._state_keys is None:
            return query[0], query.new_full((len(descriptors),), 0.5), query.new_zeros(len(descriptors), dtype=torch.bool)
        state = State(*(getattr(self, f"_state_{name}") for name in State._fields))
        return query[0], self.read_state(state, query)[0].sigmoid(), self.supported(state, query)[0]

    @torch.no_grad()
    def predict(self, descriptors):
        _, probabilities, supported = self.scores(descriptors)
        return [p if ready else None for p, ready in zip(probabilities.tolist(), supported.tolist(), strict=True)]
