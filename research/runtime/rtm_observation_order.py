"""Separate the scale of new evidence from the response to a cause ordering."""

import torch
from torch import nn


def observed(shared, fixed):
    if (
        shared.shape != (fixed.numel(), 43)
        or fixed.ndim != 1
        or not torch.isfinite(shared[:, :11]).all()
    ):
        raise ValueError("Invalid observations")
    phase = shared[:, 1:4]
    hit, before, after, p, delta, fast = shared[:, 5:11].unbind(1)
    if not (
        ((phase == 0) | (phase == 1)).all()
        and (phase.sum(1) == 1).all()
        and ((hit == 0) | (hit == 1)).all()
    ):
        raise ValueError("Invalid phase or response")
    if not all(((a >= 0) & (a <= 1)).all() for a in (fixed, p, after, before)):
        raise ValueError("Invalid probability")
    context = torch.stack(
        (
            torch.ones_like(p),
            2 * hit - 1,
            2 * after - 1,
            after - before,
            phase[:, 1],
            phase[:, 2],
        ),
        1,
    )
    common = torch.stack((fixed - p, p + delta - fixed, fast), 1)
    return fixed, common, context


def inputs(obs, z):
    fixed, common, context = obs
    if z.shape != (3, len(fixed)) or not ((z >= 0) & (z <= 1)).all():
        raise ValueError("Expected three probabilities per decision")
    avg = z.mean(0)
    d = z - avg
    common = torch.cat((common, (avg - fixed)[:, None]), 1)
    change = torch.cat((common.expand(3, -1, -1), d[..., None], d.abs()[..., None]), 2)
    return change, context


def accumulate(obs, z, y, w):
    if (
        y.shape != z.shape[1:]
        or w.shape != z.shape
        or not (w >= 0).all()
        or not torch.isfinite(w).all()
        or not torch.isfinite(y).all()
    ):
        raise ValueError("Invalid training data")
    change, context = inputs(obs, z)
    target = y - obs[0]
    rows = torch.zeros((36, 37), dtype=z.dtype, device=z.device)
    for x, weight in zip(change, w, strict=True):
        design = (x[:, :, None] * context[:, None, :]).flatten(1)
        rows += (design.T * weight) @ torch.cat((design, target[:, None]), 1)
    return rows


class ObservationOrder(nn.Module):
    def __init__(self, stats, include_order=True, penalty=0.1):
        super().__init__()
        if stats.shape != (36, 37) or not torch.isfinite(stats).all():
            raise ValueError("Invalid training moments")
        gram = stats[:, :36]
        diag = gram.diag()
        if (diag < 0).any() or not torch.allclose(gram, gram.T, rtol=1e-10, atol=1e-11):
            raise ValueError("Invalid Gram matrix")
        active = diag > 0
        if not include_order:
            active[24:] = False
        coef = torch.zeros_like(diag)
        if penalty is not None and not (0 < penalty < float("inf")):
            raise ValueError("Invalid regularization")
        if penalty is not None and active.any():
            scale = diag[active].sqrt()
            matrix = gram[active][:, active] / scale[:, None] / scale
            rhs = stats[active, -1] / scale
            matrix.diagonal().add_(penalty)
            coef[active] = torch.linalg.solve(matrix, rhs) / scale
        self.register_buffer("coefficient", coef.reshape(6, 6))

    def forward(self, obs, z):
        change, context = inputs(obs, z)
        rate = context @ self.coefficient.T
        return (obs[0] + (change * rate).sum(2)).clamp(0, 1)
