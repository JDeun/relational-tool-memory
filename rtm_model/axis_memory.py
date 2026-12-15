"""Revision-local views of one trained relation memory under all binary axis permutations."""

from hashlib import sha256
from itertools import product
from pathlib import Path

from safetensors.torch import load
import torch

from .memory import CAPABILITIES, FEATURES, RelationMemory, State, check_descriptor


AXIS_TRANSFORMS = tuple(product((0, 1), repeat=3))
PAIR_BATCH_LIMIT = 131_072


def transformed(rows):
    left, right = rows[:, CAPABILITIES:CAPABILITIES + 2].unbind(dim=1)
    encodings = []
    for flip_left, flip_right, swap in AXIS_TRANSFORMS:
        first, second = (right, left) if swap else (left, right)
        contexts = torch.stack(((first - flip_left).abs(), (second - flip_right).abs()), dim=1)
        encodings.append(torch.cat((rows[:, :CAPABILITIES], contexts, rows[:, -1:]), dim=1))
    return torch.stack(encodings)


class AxisMemory:
    """Own the read-only weights shared across independent evidence projections."""

    def __init__(self, memory, weights_digest):
        self.memory = memory
        self.weights_digest = weights_digest

    @classmethod
    def load(cls, path):
        data = Path(path).read_bytes()
        model = RelationMemory().eval().requires_grad_(False)
        model.load_state_dict(load(data), strict=True)
        return cls(model, sha256(data).hexdigest())

    @torch.no_grad()
    def project(self, observations):
        rows, descriptors, outcomes, mass, sources = self.memory.observation_batch(observations)
        count = len(rows)
        if not count:
            return AxisProjection(self.memory, ())
        views = len(AXIS_TRANSFORMS)
        positions = transformed(descriptors[0])
        alternate = torch.where(positions[..., -1].bool(), 1 - outcomes, outcomes)
        positions = torch.cat((positions, positions))
        outcomes = torch.cat((outcomes.expand(views, -1), alternate))
        mass = mass.expand(2 * views, -1)
        sources = sources.expand(2 * views, -1)
        # Retain the final states, while bounding the temporary pair tensors of each write.
        pairs = max(1, count * (count - 1) // 2)
        batch = max(1, PAIR_BATCH_LIMIT // pairs)
        states = []
        for start in range(0, 2 * views, batch):
            end = start + batch
            packed = self.memory.write_state(positions[start:end], outcomes[start:end], mass[start:end], sources[start:end])
            states.extend(State(*(field[index:index + 1] for field in packed)) for index in range(len(packed.keys)))
        return AxisProjection(self.memory, tuple(zip(states[:views], states[views:], strict=True)))


class AxisProjection:
    """Cache the signed relation views for one revision, independent of the next query."""

    def __init__(self, memory, states):
        self.memory = memory
        self.states = states

    @torch.no_grad()
    def scores(self, descriptors):
        descriptors = tuple(descriptors)
        for descriptor in descriptors:
            check_descriptor(descriptor)
        queries = self.memory.key.weight.new_tensor(descriptors).reshape(-1, FEATURES)
        if not descriptors or not self.states:
            return queries, queries.new_full((len(queries),), .5), queries.new_zeros(len(queries), dtype=torch.bool)
        probabilities, support = [], []
        for oriented, (regular, alternate) in zip(transformed(queries), self.states, strict=True):
            view = oriented.unsqueeze(0)
            primary = self.memory.read_state(regular, view)
            contrast = self.memory.read_state(alternate, view)
            logits = torch.where(view[..., -1].bool(), primary - contrast, primary + contrast) / 2
            probabilities.append(logits[0].sigmoid())
            support.append(self.memory.supported(regular, view)[0])
        average = torch.stack(probabilities).double().mean(0).to(queries)
        return queries, average, torch.stack(support).all(0)
