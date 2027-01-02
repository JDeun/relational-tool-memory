"""Controlled multiplicative binding in a small Dory write and a standalone network."""

import json

import numpy as np
import rtm_repair_memodaydory_meadowpetrel as r
import torch

t, h, o, m = r.t, r.h, r.o, r.m
SEEDS = range(76901001, 76901004)
MODES = ("add", "bind", "first", "standalone", "deep")


def product(u, v):
    return (u + v) * (1 + torch.tanh(u * v))


def write(base, x, y, p, key, external=False):
    if key in ("add", "deep"):
        return t.hidden(base, x, y, p, "late" if key == "add" else "deep")
    net, cache = base
    u, v = x @ p[0], y @ p[1]
    z = product(u, v)
    if key == "standalone":
        return torch.tanh(z)
    if key == "output":
        return (cache[2][:, -1] + torch.tanh(z)) - cache[2][:, -1]
    assert key in ("bind", "first")
    i = int(key == "bind")
    rows = cache[i] + torch.stack((u, v, z), dim=1)
    for j in range(i + 1, 3):
        rows = t.d.explicit(net, rows, j) if external else net.layer(rows, j)
    return rows[:, -1] - cache[2][:, -1]


def learn(base, pack, target, start, ix, key):
    p = [z.clone().requires_grad_() for z in start]
    opt = torch.optim.Adam(p, lr=0.015)
    for i in ix:
        opt.zero_grad(set_to_none=True)
        x, y = [v[:, i].flatten(0, 1) for v in pack]
        v = write(base, x, y, p, key)
        loss = r.penalty(torch.tanh(v @ p[2]).reshape(2, -1, 3), target[:, i], "change")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(p, 1.0)
        opt.step()
    return [v.detach() for v in p]


def fit(seed, rng):
    param, _ = o.y.train(rng)
    w = h.draw(rng, 512)
    xs = r.paired(w, param)
    direct = m.learn(xs[1], w.task, m.relation(h.query(w)))
    net, _, _, batch, main = t.f.core.foundation(seed, rng, 128)
    base = t.f.backbone(net)
    ix = (batch % 512) * 4 + torch.tensor(rng.integers(4, size=tuple(batch.shape)))
    start = t.init(rng)
    label = r.teacher(xs, param)
    data = r.inputs(xs, w.task)
    bank = {k: learn(base, data, label, start, ix, k) for k in MODES}
    return param, direct, base, bank, t.f.core.check(net, main)


def assess(system, w):
    param, direct, base, bank, _ = system
    xs = r.paired(w, param)
    q = w.task
    x, y, task = t.pack(xs[1], q)

    def pred(z, p):
        return t.scalar(z, p, task).numpy().reshape(q.shape)

    scores = {k: pred(write(base, x, y, p, k), p) for k, p in bank.items()}
    p = bank["bind"]
    z = write(base, x, y, p, "bind")
    exact = write(base, x, y, p, "bind", True)
    assert torch.equal(z, exact)
    scores["expanded"] = pred(exact, p)
    scores["reverse"] = pred(-z, p)
    scores["swap"] = pred(z.roll(4, 0), p)
    scores["output"] = pred(
        write(base, x, y, bank["standalone"], "output"), bank["standalone"]
    )
    scores.update(m.predict(xs[1], q, direct))
    scores.update(o.compare(xs[1], param, q)[0])
    grades = m.grade(q, h.query(w), scores, "add")
    assert grades["bind"] == grades["expanded"]
    return {"scores": grades}


def trial(seed):
    rng = np.random.default_rng(seed)
    system = fit(seed, rng)
    env = [assess(system, h.draw(rng, 128, i)) for i in range(10)]
    rows = [{"scores": dict(z["scores"], change=z["scores"]["bind"])} for z in env]
    return {"general": system[-1], "env": env, "margin": r.gates(rows)}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
