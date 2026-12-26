"""R990. One shared reversible write for cause and conditional outcome updates."""

import rtm_conditional_odds_fit as odds
import torch

fit = odds.fit


def axes(s, t):
    s, t = s.double(), t.double()
    return (s + t) / 2, (s - t) / 2


def forecast(x, even, odd, mode="both"):
    assert mode in ("both", "cause", "outcome")
    weighted = x.double()
    if mode != "outcome":
        weighted = weighted * even.double().softmax(-1)[..., None]
    if mode == "cause":
        odd = torch.zeros_like(odd)
    return odds.forecast(weighted, odd)


def read(fn, a, c, w):
    def score(prev, now):
        m, d = fit.rotate(prev, now)
        return fn(m, d, w).reshape(-1, 3)

    return axes(score(a, c), score(a.flip(-1), c.flip(-1)))


def train(data, fn, device, mode="both"):
    rows = data["sets"][:4]
    assert [r["version"] for r in rows] == [803, 806, 820, 825]
    prev, now = fit.inputs(rows, device)
    labels = torch.tensor(
        [r["y"] for r in rows], device=device, dtype=torch.float32
    ).reshape(-1)
    steps = torch.tensor(data["steps"], device=device, dtype=torch.long)
    assert steps.shape == (64, fit.BATCH) and len(labels) == 8192
    w = torch.zeros(8, 8, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=0.01)
    history = []
    for idx in steps:
        optimizer.zero_grad(set_to_none=True)
        e, o = read(fn, prev[idx], now[idx], w)
        p = forecast(now[idx], e, o, mode)
        loss = (p - labels[idx]).square().mean()
        loss.backward()
        assert w.grad.isfinite().all()
        optimizer.step()
        history.append(float(loss.detach()))
    return w.detach(), history
