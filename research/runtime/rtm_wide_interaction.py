"""Expose the final hidden interaction along the frozen attention dictionary."""

from unittest.mock import patch

import torch

from .rtm_projected_interaction import ProjectedInteraction


def basis(dictionary):
    if (
        dictionary.ndim != 2
        or dictionary.size(0) != 16
        or dictionary.size(1) < 16
        or dictionary.dtype != torch.float64
        or not torch.isfinite(dictionary).all()
    ):
        raise ValueError("Expected a finite FP64 attention dictionary")
    q, r = torch.linalg.qr(dictionary.T, mode="reduced")
    if r.diag().abs().min() <= r.abs().max() * 1e-12:
        raise ValueError("Rank deficient dictionary")
    return q * r.diag().sign()


def triple(z):
    if (
        z.ndim != 3
        or z.shape[1:] != (8, 2)
        or z.dtype != torch.float64
        or not torch.isfinite(z).all()
    ):
        raise ValueError("Expected FP64 experience and relation inputs")
    return torch.cat((z, z * z.new_tensor([1, 0]), z * z.new_tensor([0, 1])))


def interaction(parts, empty):
    if len(parts) % 3 or not len(parts):
        raise ValueError("Misaligned inputs")
    both, experience, relation = parts.chunk(3)
    return (both - experience) - (relation - empty)


def controls(z, mass, projected):
    if mass.shape != (1, 8, 2) or projected.shape != (16, 16):
        raise ValueError("Invalid attention factors")
    a = torch.expm1(4 * triple(z).tanh()) * mass
    c = (a / (1 + a.sum(-1, keepdim=True))).flatten(1)
    # The fixed residual cancels, and projection commutes with subtraction.
    joint = interaction(c, 0.0)
    return joint @ projected, joint, z.flatten(1)


class WideInteraction(ProjectedInteraction):
    @torch.no_grad()
    def __init__(self, reader):
        d = reader.base.dictionary
        self.basis = basis(d)
        self.projected = d @ self.basis
        if reader.head.shape != (4, d.size(1)):
            raise ValueError("Expected four original state logits")
        with patch.object(reader, "head", torch.cat([reader.head, self.basis.T])):
            super().__init__(reader)

    @torch.no_grad()
    def read(self, z):
        out = interaction(self.logits(triple(z)), self.empty)
        logits = out[:, :4]
        # Keep the original centering only for the four vocabulary logits.
        return (logits - logits.mean(-1, keepdim=True)) / self.scale, out[:, 4:]

    def score(self, z, kind):
        if kind != "internal":
            raise ValueError("Expected the internal interaction")
        return self.read(z)[1]
