"""A phase-dependent trust layer for frozen two-coordinate RTM reads."""

import torch
from torch import nn


class PhaseTrustGate(nn.Module):
    """Select a distribution over retention and five causal forecast revisions."""

    actions = ("retain", "fast", "cause", "outcome", "fixed", "odds")

    def __init__(self):
        super().__init__()
        logits = torch.zeros((12, 5, len(self.actions)), dtype=torch.float64)
        logits[..., -1] = 3.0
        self.logits = nn.Parameter(logits)

    @staticmethod
    def state(common):
        """Input order matches RevisionGate. The probability is centered at 1/2."""
        if common.shape[-1] != 7:
            raise ValueError("Expected seven observations")
        hit, seen, fresh = common[..., 1:4].unbind(-1)
        flags = common[..., 1:4]
        if not ((flags == 0) | (flags == 1)).all() or (fresh > seen).any():
            raise ValueError("Invalid observed phase")
        if not (common[..., 5].abs() <= 1).all():
            raise ValueError("Invalid centered probability")
        return ((seen + fresh) * 4 + hit * 2).long() + (common[..., 5] < 0).long()

    @staticmethod
    def basis(signal):
        if signal.shape[-1] != 2:
            raise ValueError("Expected two reader coordinates")
        v = torch.tanh(4 * signal)
        support = torch.cat((v.relu(), (-v).relu()), -1) * 0.5
        return torch.cat((1 - support.sum(-1, keepdim=True), support), -1)

    @classmethod
    def encode(cls, common, initial, current):
        if initial.shape != current.shape or initial.shape[:-1] != common.shape[:-1]:
            raise ValueError("Mismatched read shapes")
        fresh = common[..., 3:4].bool()
        signal = torch.where(fresh, current - initial, initial)
        return cls.state(common), cls.basis(signal)

    def probabilities(self, common, initial, current):
        state, basis = self.encode(common, initial, current)
        return (basis[..., None] * self.logits.softmax(-1)[state]).sum(-2)

    def forward(self, common, initial, current, retained, alternatives):
        """Alternatives follow actions[1:]. Call only after the second reply arrives."""
        if (
            alternatives.shape != (*common.shape[:-1], 5)
            or retained.shape != common.shape[:-1]
        ):
            raise ValueError(
                "Expected one retained and five alternative forecasts per input"
            )
        prob = self.probabilities(common, initial, current)
        return retained + ((alternatives - retained[..., None]) * prob[..., 1:]).sum(-1)
