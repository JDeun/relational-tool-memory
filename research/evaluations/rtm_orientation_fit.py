"""R992/993. Canonicalize outcome order once and use the common score for the outcome."""

import rtm_exchange_fit as exchange
import torch

fit = exchange.fit


def direction(a, c):
    def margin(x):
        v = x.double()
        return (v[..., 1] - v[..., 0]).sum(-1)

    prev, now = margin(a), margin(c)
    return torch.where(now == 0, prev, now).sign()


def orient(a, c):
    sign = direction(a, c)

    def canonical(x):
        return torch.where((sign < 0)[:, None, None], x.flip(-1), x)

    return canonical(a), canonical(c), sign


def axes(score, sign):
    values = score.double()
    mean = values.mean(-1, keepdim=True)
    return (values - mean) * sign.abs()[:, None], mean * sign[:, None]


def forecast(x, score, sign, mode="both"):
    e, o = axes(score, sign)
    return exchange.forecast(x, e, o.expand_as(e), mode)


def read(fn, a, c, w):
    prev, now, sign = orient(a, c)
    m, d = fit.rotate(prev, now)
    return fn(m, d, w).reshape(-1, 3), sign


def train(data, fn, device, mode="both"):
    rows = data["sets"][:4]
    assert [s["version"] for s in rows] == [803, 806, 820, 825]
    prev, now = fit.inputs(rows, device)
    labels = torch.tensor(
        [s["y"] for s in rows], device=device, dtype=torch.float32
    ).reshape(-1)
    steps = torch.tensor(data["steps"], device=device, dtype=torch.long)
    assert steps.shape == (64, fit.BATCH) and len(labels) == 8192
    w = torch.zeros(8, 8, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=0.01)
    history = []
    for idx in steps:
        optimizer.zero_grad(set_to_none=True)
        s, u = read(fn, prev[idx], now[idx], w)
        p = forecast(now[idx], s, u, mode)
        loss = (p - labels[idx]).square().mean()
        loss.backward()
        assert w.grad.isfinite().all()
        optimizer.step()
        history.append(float(loss.detach()))
    return w.detach(), history
