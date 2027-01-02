"""R1225–26. Optimize downstream utility with one bounded trust action."""

import torch

DIGEST = "f3fd0d2633978caf8f1cf1e524044cd0aec4203d018e883675875914345d51ba"
BATCH = 32


def center(delta):
    return 0.1 * torch.tanh(10 * delta)


def action(value):
    # Compare to midpoints, including an exact tie on the smaller side.
    mid = (torch.arange(20, dtype=torch.float64, device=value.device) + 0.5) / 200
    x = value.double()
    assert x.isfinite().all()
    return x.sign().long() * (x.abs()[..., None] > mid).sum(-1)


def objective(delta, gains):
    grid = torch.arange(-20, 21, device=delta.device, dtype=delta.dtype) / 200
    assert gains.shape == (len(delta), 41) and delta.ndim == 1
    weights = torch.softmax(-0.5 * ((grid - center(delta)[:, None]) / 0.02).square(), 1)
    return -1000 * (weights * gains).sum(1).mean()


def fit(train, signal, device, mode="both"):
    assert mode in ("both", "read")
    gains = torch.tensor(train[mode], device=device, dtype=torch.float32)
    assert (
        gains.shape == (128, 41) and gains.isfinite().all() and not gains[:, 20].any()
    )
    order = torch.tensor(train["order"], device=device, dtype=torch.long)
    assert order.shape == (64, BATCH)
    for epoch in order.reshape(16, -1):
        assert torch.equal(epoch.sort().values, torch.arange(128, device=device))
    w = torch.zeros(8, 8, device=device, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    losses = []
    for ids in order:
        opt.zero_grad(set_to_none=True)
        loss = objective(signal(w, ids), gains[ids])
        loss.backward()
        assert w.grad.isfinite().all() and loss.isfinite()
        opt.step()
        losses.append(float(loss.detach()))
    assert w.isfinite().all()
    return w.detach(), losses
