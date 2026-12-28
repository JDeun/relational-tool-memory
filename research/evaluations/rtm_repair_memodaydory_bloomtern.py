"""Write two pending vectors and resolve them only when the chosen result arrives."""

import json

import numpy as np
import rtm_repair_memodaydory_ebonyjay as e
import rtm_repair_memodaydory_marshkite as t
import torch

f, g, p, d, h, m, vec = e.f, e.g, e.p, e.d, e.h, e.m, t.vec
SEEDS = range(78501001, 78501004)
MODES = ("late", "early", "combined", "linear_nn", "deep")


def data(w, param):
    s, ids, x = e.record(w, param)
    y = x.sum((1, 2))
    row = e.build(s, param, ids)[0]
    target = e.revise(row, y)[0]
    items = (
        row.base.reshape(-1, 3),
        row.cross.reshape(-1, 3),
        np.repeat(row.mean, 4)[:, None],
        np.repeat(y, 4)[:, None],
    )
    return tuple(map(vec, items)), vec(target.reshape(-1, 3))


def init(rng):
    return [vec(rng.normal(0, 0.13, size=shape)) for shape in ((3, 8), (3, 8), (8, 3))]


def pending(base, u, v, params, key, expanded=False):
    x = torch.cat((u, u * 0))
    z = torch.cat((v * 0, v))
    return t.hidden(base, x, z, params, key, expanded).chunk(2)


def resolve(before, delta, mu, y, params):
    return ((before + y * delta) @ params[2]) / (1 + y * mu)


def predict(base, inputs, params, key, expanded=False):
    u, v, mu, y = inputs
    if key == "combined":
        return (t.hidden(base, u, v * y, params, "late") @ params[2]) / (1 + y * mu)
    return resolve(*pending(base, u, v, params, key, expanded), mu, y, params)


def learn(base, inputs, target, initial, ix, key):
    params = [q.clone().requires_grad_() for q in initial]
    opt = torch.optim.Adam(params, lr=0.025)
    for i in ix:
        opt.zero_grad(set_to_none=True)
        out = predict(base, [v[i] for v in inputs], params, key)
        loss = (out - target[i]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return [q.detach() for q in params]


def fit(seed, rng, keys=MODES):
    param = d.train(rng)
    worlds = [d.draw(rng, 64, k) for k in d.MODES[:8]]
    w = h.World(*(np.concatenate(v) for v in zip(*worlds, strict=True)))
    inputs, target = data(w, param)
    net, _, _, batch, main = t.f.core.foundation(seed, rng, 128)
    base = t.f.backbone(net)
    ix = (batch % 512) * 4 + torch.tensor(rng.integers(4, size=tuple(batch.shape)))
    initial = init(rng)
    bank = {k: learn(base, inputs, target, initial, ix, k) for k in keys}
    return param, base, bank, t.f.core.check(net, main)


def assess(w, system):
    param, base, bank, _ = system
    inputs, target = data(w, param)
    u, v, mu, y = inputs
    table = {k: predict(base, inputs, q, k) for k, q in bank.items()}
    q = bank["late"]
    table["exact"] = target
    table["expanded"] = predict(base, inputs, q, "late", True)
    table["output"] = predict(base, inputs, bank["linear_nn"], "output")
    table["hide"] = predict(base, (u, v, mu, y * 0), q, "late")
    table["remove"] = torch.zeros_like(target)
    table["negative"] = -table["late"]
    table["swap"] = table["late"].roll(4, 0)
    assert torch.equal(table["late"], table["expanded"])
    assert torch.allclose(table["linear_nn"], table["output"], atol=1.0e-11, rtol=0)
    scores = {
        k: p.take(v.numpy().reshape(-1, 4, 3).clip(-1, 1), w.task)
        for k, v in table.items()
    }
    err = {k: round(float((table[k] - target).square().mean()), 11) for k in MODES}
    return {
        "scores": m.grade(w.task, h.query(w), scores, "exact"),
        "error": err,
        "received": int(abs(y).sum() / 4),
    }


def margin(env):
    def counts(key):
        return np.array([s["scores"][key][:3] for s in env])

    def diff(key):
        d = counts("late") - counts(key)
        total = d.sum(0)
        return [total.tolist(), (total - d).min(0).tolist()]

    return {k: diff(k) for k in env[0]["scores"]}


def trial(seed):
    rng = np.random.default_rng(seed)
    system = fit(seed, rng)
    env = [assess(d.draw(rng, 128, k), system) for k in d.MODES]
    return {"env": env, "general": system[-1], "margin": margin(env)}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
