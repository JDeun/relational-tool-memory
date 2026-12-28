"""Project local and neighboring evidence through an internal bounded trust readout."""

import json

import numpy as np
import rtm_repair_memodaydory_fawnfinch as f
import rtm_repair_memodaydory_garnetthrush as g
import torch

s, r, c = g.s, g.r, g.c
SEEDS = range(70901001, 70901004)
WRITE = ("early", "late")
MODES = (*WRITE, "linear", "tanh")


def pack(data):
    x, h, v = data
    return f.vec(np.column_stack((x, np.ones(len(x))))), f.vec(h), f.vec(v)


def coefficient(base, x, p, kind):
    net, cache = base
    loc = x[:, [0, 1, 4]] @ p[0]
    near = x[:, 2:4] @ p[1]
    raw = loc + near
    if kind in (*WRITE, "expand"):
        k = int(kind != "early")
        offset = cache[k] + torch.stack((loc, near, raw), 1)
        if kind == "expand":
            name = "model.layers.2."
            norm = net.norm(offset) * net.w[name + "norm.weight"]
            offset = offset + net.mix(norm, name + "mixer.", net.c["layer_types"][2])
        else:
            for j in range(k + 1, 3):
                offset = net.layer(offset, j)
        raw = offset[:, -1] - cache[2][:, -1]
    elif kind == "tanh":
        raw = raw.tanh()
    elif kind == "output":
        raw = (cache[2][:, -1] + raw) - cache[2][:, -1]
    else:
        assert kind == "linear"
    return torch.tanh(raw @ p[2])


def learn(base, data, y, init, ix, mode):
    x, h, v = data
    p = [z.clone().requires_grad_() for z in init]
    opt = torch.optim.Adam(p, lr=0.023)
    for i in ix:
        opt.zero_grad(set_to_none=True)
        t = coefficient(base, x[i], p, mode)
        ((h[i] + t * v[i] - y[i]) ** 2).sum(1).mean().backward()
        torch.nn.utils.clip_grad_norm_(p, 1.0)
        opt.step()
    return [z.detach() for z in p]


def fit(rng, seed):
    system, data, key = g.train(rng)
    net, _, _, batches, main = f.core.foundation(seed, rng)
    base = f.backbone(net)
    init = [f.vec(rng.normal(0, 0.1, size=shape)) for shape in ((3, 8), (2, 8), (8, 1))]
    ix = 4 * batches + torch.tensor(rng.integers(4, size=tuple(batches.shape)))
    target = f.vec(np.eye(4)[key])
    bank = {k: learn(base, pack(data), target, init, ix, k) for k in MODES}
    bank["output"] = bank["linear"]
    return (system, base, bank), f.core.check(net, main)


def evaluate(model, rng, env):
    system, base, bank = model
    b, z = s.batch(rng, 128, env)
    data, prior, _ = g.prepare(system, b)
    x, h, v = pack(data)
    for mode, p in bank.items():
        t = coefficient(base, x, p, mode)

        def put(name, value):
            prior[name] = c.norm((h + value * v).numpy())

        put(mode, t)
        if mode in WRITE:
            put(mode + "_zero", torch.zeros_like(t))
            put(mode + "_negative", -t)
            put(mode + "_swap", t.roll(4, 0))
            put(mode + "_positive", t.clamp_min(0))
        if mode == "late":
            assert torch.equal(t, coefficient(base, x, p, "expand"))
    assert np.allclose(prior["output"], prior["linear"])
    return s.evaluate(system[0], b, z, prior)


def trial(seed):
    rng = np.random.default_rng(seed)
    model, score = fit(rng, seed)
    return {"general": score, "env": [evaluate(model, rng, i) for i in range(5)]}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
