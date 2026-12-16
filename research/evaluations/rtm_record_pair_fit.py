"""R1006. Shared record discount and optimization schedule for paired readouts."""

import rtm_recheck_budget_fit as base
import torch


def inputs(x, device, reverse=False):
    rows = torch.tensor(x, device=device, dtype=torch.float32).reshape(-1, 16)
    uvq = (
        torch.stack([rows[:, 7], rows[:, 15], rows[:, 10:12].sum(-1)], 1)
        .mul(4)
        .clamp(0, 1)
    )
    if reverse:
        rows = rows.reshape(-1, 2, 8).flip(1).reshape(-1, 16)
    m = base.train.cross.joint_hypothesis_vectors(
        rows, torch.zeros(len(rows), device=device)
    )
    return m, m[:, 24:32] - m[:, 16:24], uvq


def discount(q, s):
    a = q * (16 * s).exp()
    return a / ((1 - q) + a)


def combine(uvq, s):
    u, v, q = uvq.unbind(-1)
    return v + discount(q, s) * (u - v)


def fit(doc, fn, device, reverse=False):
    mem, d, z = inputs(doc["train"]["x"], device, reverse)
    labels = torch.tensor(
        doc["train"]["y"], device=device, dtype=torch.float32
    ).reshape(-1)
    order = torch.tensor(doc["order"], device=device, dtype=torch.long)
    assert len(labels) == len(mem) == 8192 and order.shape == (512, 32)
    w = torch.zeros(8, 8, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=0.01)
    losses = []
    for ids in order:
        optimizer.zero_grad(set_to_none=True)
        s = fn(mem[ids], d[ids], w)
        loss = (combine(z[ids], s) - labels[ids]).square().mean()
        loss.backward()
        assert w.grad.isfinite().all()
        optimizer.step()
        losses.append(float(loss.detach()))
    return w.detach(), losses
