"""A trainable gate over the retained forecast and six verified revisions."""

import torch
from torch import nn


class RevisionGate(nn.Module):
    """The stored state is per path. Nothing is written to a shared backbone."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(11, 6, dtype=torch.float64))

    @staticmethod
    def features(common, initial, current):
        # Both readings have already passed through tanh. A path lacking
        # another read cannot use a later value, even if one is supplied.
        if (
            common.shape[-1] != 7
            or initial.shape != current.shape
            or initial.shape[-1] != 2
        ):
            raise ValueError("Expected seven observations and two read coordinates")
        refresh = common[..., 3:4].bool()
        change = torch.where(refresh, current - initial, torch.zeros_like(initial))
        return torch.cat((common, initial, change), -1)

    @staticmethod
    def probabilities(x, weight):
        logits = x @ weight
        return torch.cat([torch.zeros_like(logits[..., :1]), logits], -1).softmax(-1)

    def forward(self, common, initial, current, retained, alternatives):
        """Blend forecasts for one request after the response has arrived."""
        dist = self.probabilities(self.features(common, initial, current), self.weight)
        return retained + ((alternatives - retained.unsqueeze(-1)) * dist[..., 1:]).sum(
            -1
        )
