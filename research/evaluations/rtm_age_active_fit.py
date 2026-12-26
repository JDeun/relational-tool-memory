"""R1055–56. Learn which changes are still active, preserving within-group beliefs."""

import rtm_age_fit as previous
import torch

train = previous.train
combine = previous.combine


def masses(x):
    current = x.reshape(-1, 2, 4, 2)[:, 1] * 2
    no = current[:, 0] + current[:, 3]
    yes = current[:, 1:3].sum(1)
    return torch.stack((no[:, 1], yes[:, 1], no.sum(1), yes.sum(1)), 1)


def inputs(rows, device, reverse=False):
    m, d, _ = previous.inputs(rows, device, reverse)
    z = masses(torch.tensor(rows, dtype=torch.float64)).to(
        device=device, dtype=torch.float32
    )
    return m, d, z


def classify(z):
    a, c = z[:, 2], z[:, 3]
    return torch.stack((torch.zeros_like(c), c, a, c), dim=1)


def fit(doc, fn, device, reverse=False, *, task=False):
    m, d, z = inputs(doc["train"]["x"], device, reverse)
    y = torch.tensor(doc["train"]["y"], device=device, dtype=torch.float32).reshape(-1)
    if not task:
        z = classify(z)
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
