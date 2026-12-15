"""A bounded learned prior and a separate support check for schema evidence."""

from dataclasses import dataclass
from math import isclose

import torch
from torch import nn

from .memory import CAPABILITIES


FAMILIES = {"one-context": (3, 5, 10, 12), "conjunction": (1, 2, 4, 7, 8, 11, 13, 14), "exclusive": (6, 9)}


def context_cell(descriptor):
    a, b, bad = descriptor[CAPABILITIES:]
    return 4 * a + 2 * b + bad


@dataclass
class Belief:
    weights: torch.Tensor
    observations: dict[int, int]


@dataclass(frozen=True)
class ThreeRoleBelief:
    table: int
    capabilities: frozenset[int]

    def read_joint(self, first, second, third, active):
        """Read one conditional slice with the query outcome in the low bit."""
        query = 2 * first + second
        cells = (query, *(other for other in range(4) if other != query))
        outputs = [(self.table >> (2 * cell + third)) & 1 for cell in cells]
        outputs[0] &= active
        joint = sum(output << index for index, output in enumerate(outputs))
        return tuple(float(index == joint) for index in range(16)), outputs[0]


class HypothesisSlots(nn.Module):
    def __init__(self, prior):
        super().__init__()
        if (not isinstance(prior, dict) or prior.keys() != FAMILIES.keys()
                or any(type(value) not in (int, float) or not 0 < value < 1 for value in prior.values())
                or not isclose(sum(prior.values()), 1, rel_tol=0, abs_tol=1e-8)):
            raise ValueError("Expected positive normalized weights for the three relation families.")
        self.register_buffer("prior", torch.tensor([prior[name] / len(masks) for name, masks in FAMILIES.items()
                                                  for _ in masks], dtype=torch.float64), persistent=False)
        self.register_buffer("outcomes", torch.tensor([[(mask >> (cell // 2)) & (cell % 2)
                                                         for cell in range(8)]
                                                        for masks in FAMILIES.values() for mask in masks],
                                                       dtype=torch.bool), persistent=False)
        joint_indices = []
        for cell in range(8):
            order = (cell, *(other for other in range(1, 8, 2) if other // 2 != cell // 2))
            joint_indices.append(self.outcomes[:, order].long() @ (1 << torch.arange(4)))
        self.register_buffer("joint_indices", torch.stack(joint_indices), persistent=False)

    def restore(self, rows):
        observations = {}
        for row in rows:
            cell = context_cell(row.descriptor)
            if cell in observations and observations[cell] != row.rejected:
                return None
            observations[cell] = row.rejected
        if not observations:
            return None
        matching = (self.outcomes[:, list(observations)] ==
                    self.outcomes.new_tensor(list(observations.values()))).all(dim=1)
        mass = self.prior * matching
        total = mass.sum()
        if not total:
            return None
        return Belief(mass / total, observations)

    def read(self, state, descriptor):
        cell = context_cell(descriptor)
        probability = float(state.weights @ self.outcomes[:, cell].to(state.weights.dtype))
        supported = state.observations.get(cell)
        return min(max(probability, 0), 1), supported

    def read_joint(self, state, descriptor):
        cell = context_cell(descriptor)
        masses = state.weights.new_zeros(16).scatter_add_(0, self.joint_indices[cell], state.weights)
        return tuple(masses.tolist()), state.observations.get(cell)
