"""R989. Preserve cause probabilities while updating outcome odds."""

import rtm_cause_mixture_fit as fit
import torch


def forecast(current, score):
    current = current.double()
    mass = current.sum(-1)
    no, yes = current.unbind(-1)
    weights = torch.stack((torch.zeros_like(score), score), -1).double().softmax(-1)
    numer = yes * weights[..., 1]
    denom = numer + no * weights[..., 0]
    assert ((denom > 0) | (mass == 0)).all()
    positive = mass * (numer / torch.where(mass > 0, denom, torch.ones_like(denom)))
    return positive.sum(-1) / mass.sum(-1)


def predict(fn, prev, now, w, common=False):
    memory, delta = fit.rotate(prev, now)
    s = fn(memory, delta, w).reshape(-1, 3)
    if common:
        s = s.double().mean(-1, keepdim=True).expand_as(s)
    return forecast(now, s), s


def train(data, fn, device, common=False):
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
        p, _ = predict(fn, prev[idx], now[idx], w, common)
        loss = (p - labels[idx]).square().mean()
        loss.backward()
        assert w.grad.isfinite().all()
        optimizer.step()
        history.append(float(loss.detach()))
    return w.detach(), history
