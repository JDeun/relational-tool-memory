"""R1040/1041. Learn only the correction to log odds of a change having occurred."""

import rtm_recheck_budget_fit as base
import torch

train = base.train


def masses(x):
    current = x.reshape(-1, 2, 4, 2)[:, 1] * 2
    no = current[:, 0]
    yes = current[:, 1:].sum(1)
    return torch.stack((no[:, 1], yes[:, 1], no.sum(1), yes.sum(1)), 1)


def combine(z, s):
    u, v, a, c = z.unbind(-1)
    scale = (16 * s).exp()
    return (u + scale * v) / (a + scale * c)


def inputs(rows, device, reverse=False):
    flat = torch.tensor(rows, dtype=torch.float64).reshape(-1, 16)
    assert flat.isfinite().all() and flat.min() >= 0
    side = flat.reshape(-1, 2, 8).sum(2)
    torch.testing.assert_close(side, torch.full_like(side, 0.5), rtol=0, atol=1e-10)
    z = masses(flat).to(device=device, dtype=torch.float32)
    if reverse:
        flat = flat.reshape(-1, 2, 8).flip(1).reshape(-1, 16)
    x = flat.to(device=device, dtype=torch.float32)
    m = train.cross.joint_hypothesis_vectors(x, torch.zeros(len(x), device=device))
    return m, m[:, 24:32] - m[:, 16:24], z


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
