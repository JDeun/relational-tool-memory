"""R1822. Write seven retrieved experiences and one relation to frozen attention."""

import math

import numpy as np
import rtm_trust_analog_memory as mem
import torch

study = mem.study
LOCK = "17ebab619291342252c40bec3271835df10ee3e6747df836398025f6ed33d5b9"
KINDS = ("internal", "permuted", "mixed", "direct", "nonlinear")
NAMES = (*KINDS, "same_mixed", "no_episode", "no_relation", "damaged", "masked")
PATH = mem.data.root / "rtm-autoresearch-1822-writes.npz"
TIMES = mem.data.root / "rtm-autoresearch-1822-times.json"


def episodes(train, y):
    z, q = train
    m = z[2, ..., 1::2].sum(-1).ravel()
    change = z[0, ..., 1::2].sum(-1).ravel() - m

    def encode(target):
        g, d = mem.stats(train, target, 0.1)
        return np.stack(
            [
                np.sign(g) * np.sqrt(abs(g)),
                np.sqrt(d),
                target - m,
                q[0].ravel(),
                change,
                m,
                np.zeros_like(y),
                np.ones_like(y),
            ],
            -1,
        )

    return encode(y), encode(1 - y), encode(m)


def assemble(pair, bank, index, dist, kind):
    original, flipped, masked = bank
    x = (masked if kind == "masked" else original)[index]
    if kind == "damaged":
        x[:, 0] = flipped[index[:, 0]]
    x[:, :, 6] = mem.weights(dist)
    return torch.from_numpy(
        np.concatenate([x.reshape(len(x), 56), mem.features(*pair)], 1)
    )


def writes(x, w, k):
    past = x[:, :56].reshape(-1, 7, 8) @ w[:8]
    now = x[:, 56:] @ w[8:]
    if k == "no_episode":
        past = torch.zeros_like(past)
    if k == "no_relation":
        now = torch.zeros_like(now)
    return torch.cat([past, now[:, None]], 1).transpose(1, 2)


def contrast(v):
    return ((v[:, 0] + v[:, 3]) - (v[:, 1] + v[:, 2])) * 0.5


def score(model, x, w, k):
    z = writes(x, w, k)
    if k in ("direct", "nonlinear"):
        t = z if k == "direct" else z.tanh()
        return (t[:, :, :7].sum(-1) * t[:, :, -1]).sum(-1) / math.sqrt(7)
    arm = k if k in ("permuted", "mixed", "same_mixed") else "internal"
    return contrast(model.score(z, arm))


def initial():
    w = torch.zeros((24, 8), dtype=torch.float64)
    w[:8] = (
        torch.randn(
            (8, 8), dtype=w.dtype, generator=torch.Generator().manual_seed(182201)
        )
        * 0.1
    )
    return w


def order():
    rng = torch.Generator().manual_seed(182202)
    return torch.stack([torch.randperm(896, generator=rng) for _ in range(8)]).reshape(
        448, 16
    )


def fit(model, x, ctx, y, steps, k):
    w = initial().requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    e = study.trial.RATES
    mass = torch.stack([1 - e, e], 1)
    trace = []
    for i, b in enumerate(steps):
        opt.zero_grad(set_to_none=True)
        s = score(model, x[b], w, k)
        if i == 0:
            assert s.abs().max() < 1e-10
        pred = study.predict(tuple(t.reshape(3, 2, -1)[:, :, b] for t in ctx), s)
        loss = (mass * (pred - y[b]).square()).sum(1).mean()
        loss.backward()
        assert w.grad.isfinite().all()
        if i == 0:
            first = float(w.grad.norm())
            assert first > 0
        opt.step()
        trace.append(loss.item())
    return w.detach(), np.array(trace), first


def forecast(pair, s):
    ctx = study.context(*pair)
    p = study.predict(ctx, s.repeat(2)).numpy().reshape(3, 2, -1, 7)
    for e, v in zip(mem.proj.RATES, p, strict=True):
        m, u, c, _ = mem.proj.components(*pair, e)
        np.testing.assert_allclose((v * c).sum(0), m, atol=1e-10, rtol=0)
        if s.abs().max() < 1e-10:
            np.testing.assert_allclose(v, m + u, atol=1e-10, rtol=0)
    assert p.min() >= -1e-10 and p.max() <= 1 + 1e-10
    return p.clip(0, 1)
