"""R1295–96. Learn outcome log-odds writes from a conditional change of rule prior."""

import rtm_age_fit as old
import torch

base = old.base
combine = old.combine


def masses(rows):
    # The baseline is always the first inference, even for reversed learned inputs.
    p = (2 * rows[:, 1:8:2].sum(1)).clamp(0, 1)
    return torch.stack((torch.zeros_like(p), p, 1 - p, p), 1)


def inputs(rows, device, reverse=False):
    m, d, _ = old.inputs(rows, device, reverse)
    z = masses(torch.as_tensor(rows, dtype=torch.float64).reshape(-1, 16))
    return m, d, z.to(device=device, dtype=torch.float32)


def fit(doc, fn, device, reverse=False):
    m, d, z = inputs(doc["train"]["x"], device, reverse)
    y = torch.tensor(doc["train"]["y"], device=device, dtype=torch.float32).reshape(-1)
    order = torch.tensor(doc["order"], device=device, dtype=torch.long)
    assert len(m) == len(y) == 8192 and order.shape == (512, 32)
    for ids in order.reshape(2, -1):
        assert torch.equal(ids.sort().values, torch.arange(len(y), device=device))
    w = torch.zeros(8, 8, device=device, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    losses = []
    for ids in order:
        opt.zero_grad(set_to_none=True)
        s = fn(m[ids], d[ids], w)
        loss = (combine(z[ids], s) - y[ids]).square().mean()
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        losses.append(float(loss.detach()))
    return w.detach(), losses
