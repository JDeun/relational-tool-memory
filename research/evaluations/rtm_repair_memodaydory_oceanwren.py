"""Train shared and conditional memory on the actual paired tool response."""

import json

import numpy as np
import rtm_repair_memodaydory_riverharrier as t
import torch

a, b, l, c, r, f, vec = t.a, t.b, t.l, t.c, t.r, t.f, t.vec
w, d = a.w, a.d
SEEDS = range(72501001, 72501003)


def likelihood(m, q, z, h, v):
    plans, link = r.plan(m, q, {"old": h + v})
    pick = plans["old"][0]
    reading = w.probe(q, z, pick)
    freq = m[0][1][d.strata(q), pick, reading]
    y = w.fire(q, z)
    pair = np.eye(4)[y @ r.KEY]
    bits = (c.BITS[None] == y[:, None]).astype(float)
    score = link @ np.concatenate((pair[:, :, None], bits), axis=2)
    assert score.shape == (len(q.x), 4, 3)
    return freq, score


def response(trust, h, v, freq, score):
    mass = (h + v * trust.reshape(-1, 1)).clamp(min=0.0001) * freq
    pred = (mass[:, :, None] * score).sum(1) / mass.sum(1, keepdim=True)
    logp = pred.log()
    return -0.5 * (logp[:, 0] + logp[:, 1:].mean(1)).mean()


def learn(base, e, parts, start, ix, mode):
    p = [q.clone().requires_grad_() for q in start]
    opt = torch.optim.Adam(p, lr=0.016)
    x = t.inputs(e)
    rows = 4 * ix[:, :, None] + torch.arange(4)
    for i, j in zip(ix, rows.flatten(1), strict=True):
        opt.zero_grad(set_to_none=True)
        pred = t.read(t.states(base, x[i], p, mode)[:, -1], p)
        loss = response(pred, *(v[j] for v in parts))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(p, 1.0)
        opt.step()
    return [q.detach() for q in p]


def fit(seed, rng):
    m = r.train(rng)
    batch, z = l.batch(rng, 512)
    data = a.data(m, batch)
    e, h, v = data
    key = z.change @ r.KEY
    model = m, a.fit(data, key), b.learn(data, key)
    parts = [vec(u) for u in (h, v, *likelihood(m, batch.query, z, h, v))]
    net, _, _, ix, main = f.core.foundation(seed, rng, 128)
    base = f.backbone(net)
    start = t.init(rng)
    bank = {k: learn(base, e, parts, start, ix % 512, k) for k in t.MODES}
    alt = {k: t.learn(base, data, key, start, ix % 512, k) for k in ("write", "plain")}
    return (model, base, bank, f.core.check(net, main)), alt


def trial(seed):
    rng = np.random.default_rng(seed)
    system, alt = fit(seed, rng)
    model, base, bank, gen = system
    m = model[0]
    groups = []
    for mode in range(len(l.TEST)):
        batch, z = l.batch(rng, 128, mode)
        prior = t.priors(system, batch)
        e, h, v = a.data(m, batch)
        x = t.inputs(e)

        def val(p, k, x=x):
            return t.read(t.states(base, x, p, k)[:, -1], p).numpy().reshape(-1, 1)

        for k, p in alt.items():
            prior[k + "_mse"] = c.norm(h + v * val(p, k))
        groups.append((batch, z, prior, h, v, val(bank["write"], "write")))
    out = []
    for i, (batch, z, prior, h, v, _) in enumerate(groups):
        prior["mixed"] = c.norm(h + v * groups[i - 1][-1])
        scores = a.evaluate(m, batch, z, prior)
        assert all(s["write"] == s["expanded"] for s in scores.values())
        out.append(scores)
    return {"env": out, "general": gen}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
