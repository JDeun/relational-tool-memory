"""Write query-independent experience and contrast memories for six approved fields."""

from itertools import combinations, permutations
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn

FIELDS = 6
WIDTH = 32
POINT_COUNT = 1 << FIELDS
RENAMINGS = np.array([[sum(((point >> old) & 1) << new for new, old in enumerate(order))
                       for point in range(POINT_COUNT)] for order in permutations(range(FIELDS))], dtype=np.int64)


def canonical_observations(points, outcomes, queries, actions=None):
    """Return observation/outcome pairs in the same order under every field renaming."""
    limit = 8 if actions is not None else 16
    if points.ndim != 2 or points.shape != outcomes.shape or points.shape[1] > limit:
        raise ValueError(f"Expected aligned batches of up to {limit} six-field observations.")
    output = np.empty((len(points), points.shape[1] + int(actions is not None)), dtype=np.int64)
    for start in range(0, len(points), 96):
        end = start + 96
        relative = points[start:end] ^ queries[start:end, None]
        values = np.sort(2 * RENAMINGS[:, relative] + outcomes[start:end], axis=-1)
        first = min(points.shape[1], 8)
        factors = (2 * POINT_COUNT) ** np.arange(first, dtype=np.int64)[::-1]
        packed = values[..., :first] @ factors
        if actions is not None:
            relative_action = RENAMINGS[:, actions[start:end] ^ queries[start:end]]
            packed = POINT_COUNT * packed + relative_action
            values = np.concatenate((values, relative_action[..., None]), axis=-1)
        if points.shape[1] > first:
            eligible = packed == packed.min(axis=0, keepdims=True)
            factors = (2 * POINT_COUNT) ** np.arange(points.shape[1] - first, dtype=np.int64)[::-1]
            packed = np.where(eligible, values[..., first:] @ factors, np.iinfo(np.int64).max)
        smallest = packed.argmin(0)
        output[start:end] = values[smallest, np.arange(len(smallest))]
    return output


class MultiFieldMemory(nn.Module):
    def __init__(self, paired, *, field_addressed=False):
        super().__init__()
        self.paired = paired
        self.field_addressed = field_addressed
        self.experience = nn.Sequential(nn.Linear(2, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.write = nn.Sequential(nn.Linear(4, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH))
        self.read = nn.Sequential(nn.Linear(2 * WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, 1))

    def state(self, observations, outcomes):
        left, right = torch.triu_indices(observations.shape[1], observations.shape[1], 1, device=observations.device)
        edges = (observations[:, left] != observations[:, right]).sum(-1) == 1
        return observations, outcomes, left, right, edges

    def forward(self, observations, outcomes, queries):
        observations, outcomes, left, right, edges = self.state(observations, outcomes)
        distance = (queries[:, :, None] != observations[:, None]).float().mean(-1)
        labels = outcomes[:, None].expand_as(distance)
        single = self.experience(torch.stack((distance, labels), dim=-1))
        weights = (-4 * distance).exp()
        experience = (weights.unsqueeze(-1) * single).sum(-2) / weights.sum(-1, keepdim=True)
        if self.paired:
            near_first = distance[..., left] < distance[..., right]
            nearest = torch.where(near_first, distance[..., left], distance[..., right])
            farthest = torch.where(near_first, distance[..., right], distance[..., left])
            near_label = torch.where(near_first, labels[..., left], labels[..., right])
            far_label = torch.where(near_first, labels[..., right], labels[..., left])
            tokens = torch.stack((nearest, farthest, near_label, far_label), dim=-1)
            mass = (-4 * nearest).exp() * edges[:, None]
        else:
            tokens = torch.stack((distance, distance, labels, labels), dim=-1)
            mass = weights
        written = self.write(tokens) * mass.unsqueeze(-1)
        if self.field_addressed:
            field = (observations[:, left] != observations[:, right]).to(written)
            field_mass = torch.einsum("bqp,bpd->bqd", mass, field)
            field_slots = torch.einsum("bqpw,bpd->bqdw", written, field) / (field_mass[..., None] + .05)
            present = (field_mass > 0).sum(-1, keepdim=True).clamp_min(1)
            slots = field_slots.tanh().sum(-2) / present
        else:
            slots = written.sum(-2) / (mass.sum(-1, keepdim=True) + .05)
        return self.read(torch.cat((experience, slots), dim=-1)).squeeze(-1)


class Policy:
    def __init__(self, family, fields, flips, inverted=0):
        self.family, self.fields, self.flips, self.inverted = family, fields, flips, inverted

    def bits(self, point):
        return tuple(((point >> index) & 1) ^ flip for index, flip in zip(self.fields, self.flips, strict=True))

    def outcome(self, point):
        inputs = self.bits(point)
        if self.family == 0:
            result = inputs[0]
        elif self.family == 1:
            result = inputs[0] & inputs[1]
        elif self.family == 2:
            result = sum(inputs) % 2
        elif self.family == 3:
            result = int(sum(inputs) >= 2)
        else:
            result = inputs[1] if inputs[0] else inputs[2]
        return result ^ self.inverted

    def sqlite_condition(self):
        names = [f"(1-x{index})" if flip else f"x{index}" for index, flip in zip(self.fields, self.flips, strict=True)]
        if self.family == 0:
            result = names[0]
        elif self.family == 1:
            result = f"({names[0]} AND {names[1]})"
        elif self.family == 2:
            result = "(" + "+".join(names) + ")%2"
        elif self.family == 3:
            result = "(" + "+".join(names) + ">=2)"
        else:
            result = f"(CASE WHEN {names[0]} THEN {names[1]} ELSE {names[2]} END)"
        return f"(({result}) = {self.inverted})"


def policies():
    # Enumerate parameterizations with their multiplicity within each family.
    fields = tuple(range(FIELDS))
    groups = [
        [(index,) for index in fields],
        list(combinations(fields, 2)),
        [columns for size in (2, 3) for columns in combinations(fields, size)],
        list(combinations(fields, 3)),
        [(gate, *branches) for gate in fields for branches in combinations([i for i in fields if i != gate], 2)],
    ]
    return tuple(tuple(Policy(family, columns, tuple((flags >> i) & 1 for i in range(len(columns))), inverted)
                       for columns in shape for flags in range(1 << len(columns))
                       for inverted in ((0, 1) if family in (1, 2) else (0,)))
                 for family, shape in enumerate(groups))


def point_table():
    return [[(point >> index) & 1 for index in range(FIELDS)] for point in range(1 << FIELDS)]


def load_models(directory, names=("relation", "individual")):
    models = {}
    for name in names:
        model = MultiFieldMemory(name != "individual", field_addressed=name == "field").eval()
        model.load_state_dict(load_file(directory / f"{name}.safetensors"))
        models[name] = model
    return models


def save_model(model, directory, name):
    path = Path(directory) / f"{name}.safetensors"
    save_file({key: value.detach().cpu() for key, value in model.state_dict().items()}, path)
    return path
