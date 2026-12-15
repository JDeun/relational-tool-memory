"""Read canonically ordered execution vertices with optional contrast edges."""

import numpy as np
import torch
from torch import nn

from rtm_multi_field_memory import FIELDS, canonical_observations

WIDTH = 32


def encode(positions, results, queries):
    count = queries.shape[1]
    records = np.repeat(positions, count, axis=0)
    outcomes = np.repeat(results, count, axis=0)
    encoded = canonical_observations(records, outcomes, queries.reshape(-1))
    return torch.from_numpy(encoded.reshape(*queries.shape, positions.shape[1]))


class ConnectedMemory(nn.Module):
    def __init__(self, connected):
        super().__init__()
        self.connected = connected
        self.embedding = nn.Sequential(nn.Linear(FIELDS + 1, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key = nn.Linear(WIDTH, WIDTH)
        self.value = nn.Linear(WIDTH, WIDTH)
        self.update = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.output = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 1))

    def represent(self, encoded):
        names = torch.arange(1, FIELDS + 1, device=encoded.device)
        fields = ((encoded.unsqueeze(-1) >> names) & 1).to(self.embedding[0].weight)
        labels = (encoded & 1).to(fields).unsqueeze(-1)
        vertices = self.embedding(torch.cat((fields, labels), dim=-1))
        affinity = self.query(vertices) @ self.key(vertices).transpose(-1, -2) / WIDTH ** .5
        self_edges = torch.eye(encoded.shape[-1], dtype=torch.bool, device=encoded.device)
        allowed = self_edges
        if self.connected:
            changes = (fields.unsqueeze(-3) != fields.unsqueeze(-2)).sum(-1)
            allowed = self_edges | (changes == 1)
        weights = affinity.masked_fill(~allowed, -torch.inf).softmax(-1)
        explored = weights @ self.value(vertices)
        self_gate = affinity.diagonal(dim1=-2, dim2=-1).sigmoid().unsqueeze(-1)
        memories = vertices + self.update(torch.cat((vertices, self_gate * explored), dim=-1))
        return memories.mean(dim=-2)

    def read_encoded(self, encoded):
        return self.output(self.represent(encoded)).squeeze(-1)

    def forward(self, observations, outcomes, queries):
        masks = 2 ** torch.arange(FIELDS, device=observations.device)
        points = (observations.long() * masks).sum(-1).detach().cpu().numpy()
        requested = (queries.long() * masks).sum(-1).detach().cpu().numpy()
        labels = outcomes.detach().long().cpu().numpy()
        encoded = encode(points, labels, requested).to(observations.device)
        return self.read_encoded(encoded)
