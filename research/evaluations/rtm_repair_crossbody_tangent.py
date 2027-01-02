"""Compare the frozen last block with its local linear response to a write."""

import numpy as np
import rtm_repair_guard_fit as guard
import torch
from torch import nn

old = guard.old


@torch.enable_grad()
def tangent(slot):
    """Return dF/du at u=0 and F(0), with both option orders balanced.

    Each row has its own perturbation. The tail processes rows independently,
    so a single vector-Jacobian product gives the full set of row derivatives.
    """
    if slot.x.ndim != 3 or slot.x.shape[1] != 2:
        raise ValueError("Expected two displays per prompt")
    n, _, d = slot.x.shape
    if not n or not d:
        raise ValueError("Empty prompt or feature axis")
    u = torch.zeros(n, d, dtype=torch.float32, device=slot.x.device, requires_grad=True)
    _, logits = slot.read(old.write(slot, u))
    if logits.shape != (n, 2, 2) or not torch.isfinite(logits).all():
        raise ArithmeticError("Invalid no-write logits")
    value = old.balance(logits.double())
    (grad,) = torch.autograd.grad(value.sum(), u)
    if not torch.isfinite(grad).all() or not torch.isfinite(value).all():
        raise ArithmeticError("Nonfinite tangent")
    return grad.detach(), value.detach()


def margin(base, grad, delta):
    """Add the first-order response once to the captured no-write margin."""
    return base.double() + (grad.double() * delta.double()).sum(-1)


@torch.enable_grad()
def fit(grad, features, base, score, v, z, index, seed):
    """Fit a separate adapter with frozen derivatives and R6645/46 batches.

    Returns the detached 16-by-d write matrix and the total, action and literal
    losses before each optimizer update.
    """
    if (
        grad.ndim != 2
        or grad.shape[0] != 96
        or grad.shape[1] < 2
        or features.shape != (96, 2, 6)
        or base.shape != (96,)
        or score.shape != (96,)
        or not all(torch.isfinite(a).all() for a in (grad, features, base, score))
    ):
        raise ValueError("Expected 96 finite paired training examples")
    if (
        isinstance(index, bool)
        or not isinstance(index, (int, np.integer))
        or not (0 <= index < len(z["row"]))
    ):
        raise ValueError("Invalid seed index")
    rows, ids, target = (np.asarray(z[k][index]) for k in ("row", "ids", "target"))
    if (
        rows.shape != (4096,)
        or rows.dtype.kind not in "iu"
        or rows.min() < 0
        or rows.max() >= 48
        or ids.shape != (4096, 2)
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= len(v["part"])
        or target.shape != (4096,)
        or not np.isfinite(target).all()
        or target.min() < -1e-12
        or target.max() > 1 + 1e-12
    ):
        raise ValueError("Invalid training indices or targets")
    guard.prev.check_blocks(rows, ids, v["reverse"], target)
    y = torch.as_tensor(target, dtype=torch.double)
    ix = np.stack((rows, rows + 48))
    grad, base = grad.detach(), base.detach()
    with torch.no_grad():
        parts = torch.from_numpy(v["part"][ids])
        x = guard.encode(features[ix], parts, base[ix], score[ix])
    if x.shape != (2, 4096, 16):
        raise ValueError("Unexpected paired encoding")

    generator = torch.Generator().manual_seed(seed)
    matrix = nn.Parameter(
        torch.randn(16, grad.shape[1], dtype=torch.float32, generator=generator) * 0.01
    )
    opt = torch.optim.Adam([matrix], lr=0.003)
    curve = []
    for batch in np.arange(4096).reshape(128, 32):
        idx = ix[:, batch].reshape(-1)
        tx = x[:, batch].reshape(64, 16)
        delta = old.bounded(tx @ matrix)
        answer = margin(base[idx], grad[idx], delta)
        action = guard.prev.objective(answer[:32], y[batch], True)
        literal = nn.functional.smooth_l1_loss(answer[32:], base[idx[32:]])
        loss = action + 0.5 * literal
        if not torch.isfinite(loss):
            raise ArithmeticError("Unstable tangent fit")
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(torch.stack((loss, action, literal)).detach())
    if not torch.isfinite(matrix).all():
        raise ArithmeticError("Nonfinite fitted tangent weights")
    return matrix.detach(), torch.stack(curve).numpy()
