"""R1241–42. Shared cyclic scorer of the four competing causes."""

import rtm_age_fit as age
import torch

DIGEST = "bc74e63ee5019d9d46e9516fa8d0e59cf960c3a95f8480165445086e578fd62e"
BATCH = 32


def inputs(rows, device, reverse=False):
    flat = torch.tensor(rows, dtype=torch.float64).reshape(-1, 2, 4, 2)
    views = torch.stack([flat.roll(-i, 2) for i in range(4)], 1)
    return age.inputs(views.reshape(-1, 16).tolist(), device, reverse)


def weights(delta):
    return 0.8 * torch.tanh(20 * delta)


def predict(delta, mass):
    assert delta.shape == (len(mass), 4)
    q = (mass * weights(delta).exp()[:, None, :, None]).sum(2)
    return q[:, :, 1] / q.sum(2)


def fit(train, signal, device):
    mass = torch.tensor(train["mass"], device=device, dtype=torch.float32)
    y = torch.tensor(train["y"], device=device, dtype=torch.float32)
    assert mass.shape == (384, 16, 4, 2) and y.shape == (384, 16) and mass.min() >= 0
    order = torch.tensor(train["order"], device=device, dtype=torch.long)
    assert order.shape == (192, 8)
    for epoch in order.reshape(4, -1):
        assert torch.equal(epoch.sort().values, torch.arange(384, device=device))
    w = torch.zeros(8, 8, device=device, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    losses = []
    for blocks in order:
        ids = (blocks[:, None] * 4 + torch.arange(4, device=device)).flatten()
        opt.zero_grad(set_to_none=True)
        p = predict(signal(w, ids).reshape(8, 4), mass[blocks])
        loss = 1000 * (p - y[blocks]).square().mean()
        loss.backward()
        assert w.grad.isfinite().all() and loss.isfinite()
        opt.step()
        losses.append(float(loss.detach()))
    assert w.isfinite().all()
    return w.detach(), losses
