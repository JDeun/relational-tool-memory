"""Direction-aware last-MLP write for frozen two-channel triplet readers."""

import torch
from torch import nn


class DirectionWrite(nn.Module):
    """Use an explicit count per stream so histories cannot leak across batches."""

    def __init__(self, directions, posterior):
        super().__init__()
        if directions.ndim != 2 or directions.shape[0] != 2 or posterior.shape != (13,):
            raise ValueError("Expected two directions and thirteen posterior levels")
        if not torch.isfinite(directions).all() or not torch.allclose(
            directions.norm(dim=1), directions.new_ones(2), atol=1e-5, rtol=0
        ):
            raise ValueError("Expected unit directions")
        if (
            not ((posterior >= 0) & (posterior <= 1)).all()
            or posterior[6] != 0.5
            or not (posterior[1:] > posterior[:-1]).all()
        ):
            raise ValueError("Invalid posterior")
        self.register_buffer("directions", directions.detach().clone())
        self.register_buffer("posterior", posterior.detach().to(directions).clone())

    @staticmethod
    def count(before, reports):
        if (
            before.shape != reports.shape
            or before.shape[-1] != 12
            or before.dtype != torch.bool
            or not (reports.abs() == 1).all()
        ):
            raise ValueError("Expected twelve forecasts and purchased reports")
        return (before == (reports > 0)).sum(-1)

    def signal(self, ends, k, hard=False):
        if k.dtype != torch.long or not ((k >= 0) & (k <= 12)).all():
            raise ValueError("Count outside [0,12]")
        if ends.shape[-2:] != (2, 2) or not (ends.abs() <= 1.00001).all():
            raise ValueError("Invalid signed memory pair")
        w = self.posterior[k].unsqueeze(-1)
        if hard:
            return torch.where(
                w > 0.5, ends[..., 0, :], torch.where(w < 0.5, ends[..., 1, :], 0.0)
            )
        return w * ends[..., 0, :] + (1 - w) * ends[..., 1, :]

    def forward(self, x, ends, k, order, hard=False):
        # One call per decision. Input axes are example, option order, hidden.
        shift = self.signal(ends, k, hard) @ self.directions
        return (
            x
            + 0.1
            * torch.linalg.vector_norm(x, dim=-1, keepdim=True)
            * order[:, None]
            * shift[..., None, :]
        )
