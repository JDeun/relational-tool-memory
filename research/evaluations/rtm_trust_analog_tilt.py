"""R1839. Update four competing causes with a shared factor across both replies."""

import math

import numpy as np
import rtm_trust_analog_causes as causes
import rtm_trust_analog_learn as learn
import torch

mem, exp, net = learn.mem, learn.exp, learn.trial.net
ARMS = learn.ARMS
PATH = mem.data.root / "rtm-autoresearch-1839-tilt.npz"
TIMES = mem.data.root / "rtm-autoresearch-1839-times.json"


def score(model, x, w, k):
    z = exp.writes(x, w, k)
    if k in ("direct", "nonlinear"):
        if k == "nonlinear":
            z = z.tanh()
        signal = z[..., :7].sum(-1) * z[..., -1] / math.sqrt(7)
        return net.base.center(signal[:, ::2] - signal[:, 1::2])
    return model.score(z, k if k in ("permuted", "mixed", "same_mixed") else "internal")


def factors(s):
    return (math.log(2.0) * s.tanh()).exp()


def predict(j, s):
    weighted = j * factors(s)[..., None, :, :, None]
    return weighted[..., 1].sum(-1) / weighted.sum((-2, -1))


def context(pair):
    return torch.from_numpy(
        np.stack([causes.joint(pair, e)[0] for e in mem.proj.RATES])
    )


def fit(model, after, ctx, y, k):
    w = exp.initial().requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    e = mem.study.trial.RATES
    mass = torch.stack([1 - e, e], 1)
    states = learn.schedule()
    trace = []
    for i, b in enumerate(exp.order()):
        sid = states[i // 56, b]
        opt.zero_grad(set_to_none=True)
        s = score(model, after[sid, b], w, k)
        if i == 0:
            assert s.abs().max() < 1e-10
        pred = predict(ctx[:, :, b], s)
        assert pred.shape == (3, 2, len(b))
        wt = torch.where(sid == 0, s.new_tensor(4.0), s.new_tensor(4 / 7))
        loss = (wt * mass * (pred - y[b]).square()).sum(1).mean()
        loss.backward()
        assert w.grad.isfinite().all()
        if i == 0:
            first = float(w.grad.norm())
            assert first > 0
        opt.step()
        trace.append(loss.item())
    return w.detach(), np.array(trace), first
