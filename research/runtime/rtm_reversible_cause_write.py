"""Recompute a cause write from the untouched request and current evidence."""

import torch


class ReversibleCauseWrite(torch.nn.Module):
    """Three named alternatives and an implicit fourth, unchanged state."""

    @staticmethod
    def complete(x):
        if (
            x.shape[-1:] != (3,)
            or not x.is_floating_point()
            or not torch.isfinite(x).all()
            or (x < 0).any()
        ):
            raise ValueError("Expected three finite nonnegative probabilities")
        # Fixed summation order keeps simultaneous permutations equivariant.
        rest = 1 - x.sort(dim=-1).values.sum(-1, keepdim=True)
        if (rest < -1e-12).any():
            raise ValueError("Probability mass exceeds one")
        return torch.cat((x, rest.clamp_min(0)), dim=-1)

    def forward(self, original, first, verified):
        if original.shape != first.shape or original.shape != verified.shape:
            raise ValueError("Mismatched causes")
        self.complete(original)
        diff = (self.complete(verified) - self.complete(first)).abs()
        gate = (0.5 * diff.sort(dim=-1).values.sum(-1, keepdim=True)).clamp(0, 1)
        return torch.lerp(original, verified, gate), gate
