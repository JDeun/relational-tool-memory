"""R1063–64. Learn a residual on all-reply odds from the response curve."""

import rtm_age_fit as old
import torch

train, combine = old.train, old.combine


def masses(x):
    p = x.reshape(-1, 16)[:, 15] * 8
    assert p.isfinite().all() and p.min() >= 0 and p.max() <= 1
    return torch.stack((torch.zeros_like(p), p, 1 - p, p), dim=1)


def inputs(rows, device, reverse=False):
    m, d, _ = old.inputs(rows, device, reverse)
    z = masses(torch.tensor(rows, dtype=torch.float64)).to(
        device=device, dtype=torch.float32
    )
    return m, d, z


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
