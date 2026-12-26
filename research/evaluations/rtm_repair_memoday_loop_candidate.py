"""Optional refinement of an already computed RTM write, never of its evidence.

A research candidate, not a Dory implementation. The candidate takes no
likelihoods, history buffers, or ground truth. Steps are computation only.
"""

import torch
from torch import nn


class RefineWrite(nn.Module):
    """Preserve the one-pass write and share a low-rank residual across refinements."""

    def __init__(self, width, rank=4):
        super().__init__()
        if width < 1 or rank < 1:
            raise ValueError("Expected positive channel and rank counts")
        self.width = width
        self.encode = nn.Linear(2 * width + 2, rank)
        self.update = nn.Linear(rank, width, bias=False)
        self.gate = nn.Linear(rank, width)
        # Start from exactly the old predictions at every budget. The output
        # projection has a gradient before the gate has to learn anything.
        nn.init.zeros_(self.update.weight)

    def forward(self, anchor, first, active, budget=1):
        """Compute from clean state, existing proposal and a Boolean write mask.

        anchor and first represent the same answer positions. active is set
        by the original write decision, not by token relevance alone.
        Recompute first from the original evidence after a repair or rollback.
        """
        if type(budget) is not int or budget not in range(1, 5):
            raise ValueError("One to four passes")
        if (
            anchor.ndim < 2
            or anchor.shape != first.shape
            or anchor.shape[-1] != self.width
            or active.dtype != torch.bool
            or active.shape != anchor.shape[:-1]
        ):
            raise ValueError("Mismatched state or intervention mask")
        use = active.unsqueeze(-1)
        state = torch.where(use, first, anchor)
        for step in range(2, budget + 1):
            # Preserve the original state and proposed change as separate inputs.
            progress = torch.full_like(state[..., :1], step / budget)
            limit = torch.full_like(progress, budget / 4)
            joined = torch.cat((anchor, state - anchor, progress, limit), dim=-1)
            latent = torch.tanh(self.encode(joined))
            beta = torch.sigmoid(self.gate(latent))
            proposed = first + self.update(latent)
            state = torch.where(use, state + beta * (proposed - state), anchor)
        return state
