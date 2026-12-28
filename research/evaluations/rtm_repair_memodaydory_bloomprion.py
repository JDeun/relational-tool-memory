"""A bounded residual over a common direct estimate, with exact action-only skips."""

import json
import math

import numpy as np
import rtm_repair_memodaydory_citrusswift as cert
import rtm_repair_memodaydory_fawnfinch as f
import torch

h, c, g, core = f.h, f.c, f.g, f.core
SEEDS = range(66701001, 66701003)
CAP = math.log(1.5) / 2
MODES = ("early", "middle", "split", "direct", "mlp")


def correction(base, x, w, m, scale):
    if scale == (0, 0):
        return torch.zeros_like(x[2][:, :4])
    state = f.hidden(base, x, w, m, scale)
    if m in (*MODES[:3], "output"):
        state = state - base[1][2][:, -1]
    return CAP * torch.tanh(state @ w[5])


def make(system, o, k, p, obs=None):
    common = h.blend(h.links(o, system[2])["blend"], p)
    return f.features(o, k, p, obs), common


def training(system, rng):
    rows = []
    for e in (0, 1, 1, 2):
        for post in (False, True):
            o, z = g.panel(rng, e, 128)
            k, j = h.read(system, o, "corrected")
            if post:
                a, y, p = c.act(o, z, j)
                x, v = make(system, o, k, p, (a, y))
            else:
                x, v = make(system, o, k, j.sum(2).mean(1))
            rows.append(
                (*x, f.vec(np.log(v)), torch.tensor(g.target(o, z) @ np.array([2, 1])))
            )
    return [torch.cat(b) for b in zip(*rows, strict=True)]


def learn(base, init, train, batches, m):
    w = [p.clone().requires_grad_() for p in init]
    opt = torch.optim.Adam(w, lr=0.022)
    *x, prior, y = train
    for i in batches:
        opt.zero_grad(set_to_none=True)
        scores = prior[i] + correction(base, [a[i] for a in x], w, m, (1, 1))
        torch.nn.functional.cross_entropy(scores, y[i]).backward()
        torch.nn.utils.clip_grad_norm_(w, 1.0)
        opt.step()
    return [p.detach() for p in w]


def fit(rng, seed):
    system = h.fit(rng)
    net, _, _, batches, main = core.foundation(seed, rng)
    base = f.backbone(net)
    init = [
        f.vec(rng.normal(0, 0.13, size=s))
        for s in [(8, 8)] * 3 + [(4, 8), (20, 8), (8, 4)]
    ]
    data = training(system, rng)
    bank = {m: learn(base, init, data, batches, m) for m in MODES}
    bank["output"] = bank["direct"]
    return (system, base, bank), core.check(net, main)


def apply(base, x, p, w, m, s, need):
    out = p.copy()
    i = np.flatnonzero(need)
    if len(i):
        delta = correction(base, [v[i] for v in x], w, m, s).numpy()
        assert abs(delta).max() <= CAP
        v = p[i] * np.exp(delta)
        out[i] = v / v.sum(1, keepdims=True)
    return out


def predict(model, o, k, p, obs=None):
    system, base, bank = model
    x, common = make(system, o, k, p, obs)
    need = ~cert.safe(common).all(1)
    out = {name: h.blend(v, p) for name, v in h.links(o, system[2]).items()}
    for mode, w in bank.items():
        for suffix, s in (core.v.ABLATE if mode in MODES[:3] else {"": (1, 1)}).items():
            allrows = apply(base, x, common, w, mode, s, np.ones_like(need))
            some = apply(base, x, common, w, mode, s, need)
            assert np.array_equal(c.decide(allrows), c.decide(some))
            out[mode + suffix] = some
    assert np.allclose(out["direct"], out["output"], atol=1.0e-12, rtol=0)
    return out, int(need.sum())


def changes(key, out):
    old = c.decide(out["blend"])[:, 2] == key
    score = {}
    for name, p in out.items():
        hit = c.decide(p)[:, 2] == key
        score[name] = [int((hit & ~old).sum()), int((old & ~hit).sum())]
    return score


def evaluate(model, rng, e):
    o, z = g.panel(rng, e, 128)
    k, j = h.read(model[0], o, "corrected")
    pre, i = predict(model, o, k, j.sum(2).mean(1))
    a, y, p = c.act(o, z, j)
    post, l = predict(model, o, k, p, (a, y))
    key = g.target(o, z) @ np.array([2, 1])
    return {
        "scores": f.compare(key, pre, post),
        "calls": [i, l],
        "pre": changes(key, pre),
        "post": changes(key, post),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    model, general = fit(rng, seed)
    return {"general": general, "env": [evaluate(model, rng, e) for e in range(4)]}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
