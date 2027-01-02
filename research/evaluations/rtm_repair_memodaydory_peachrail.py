"""Paired event and learned relational prior at matched internal or readout sites."""

import json

import numpy as np
import rtm_repair_memodaydory_coastkite as core
import rtm_repair_memodaydory_greenprion as g
import torch

SEEDS = range(64601001, 64601003)
MODES = ("early", "middle", "split", "linear", "mlp", "output")


def features(data, prior):
    local = (data[-1][:, :, None] == np.arange(4)).astype(float)

    def pair(v):
        return core.v.vec(np.concatenate([v, v[..., g.FLIP]], -1))

    return pair(local), pair(np.log(4 * prior))


def backbone(net):
    x = core.v.vec(np.eye(8)[None, :5])
    a = net.layer(x, 0)
    b = net.layer(a, 1)
    return net, (a, b, net.layer(b, 2))


def state(base, x, p, mode, scale=(1, 1)):
    net, cache = base
    ev, r = x
    rows = scale[0] * (ev @ p[0])
    q = scale[1] * (r @ p[1])
    pool = rows.sum(1) / 2
    if mode == "linear":
        return pool + q
    if mode == "mlp":
        return torch.tanh(pool + q)
    if mode == "output":
        return cache[2][:, -1] + pool + q
    a = torch.cat([rows, pool[:, None]], 1)
    b = torch.cat([torch.zeros_like(rows), q[:, None]], 1)
    if mode == "middle":
        h = cache[1] + a + b
    elif mode == "early":
        h = net.layer(cache[0] + a + b, 1)
    else:
        assert mode == "split"
        h = net.layer(cache[0] + b, 1) + a
    return net.layer(h, 2)[:, -1]


def logits(base, x, p, mode, scale=(1, 1)):
    return state(base, x, p, mode, scale) @ p[2] + p[3]


def learn(base, x, y, init, batches, mode):
    p = [a.clone().requires_grad_() for a in init]
    opt = torch.optim.Adam(p, lr=0.025)
    for i in batches:
        opt.zero_grad(set_to_none=True)
        s = logits(base, tuple(v[i] for v in x), p, mode)
        loss = torch.nn.functional.cross_entropy(s, y[i])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(p, 1.0)
        opt.step()
    return [v.detach() for v in p]


def training(rng):
    packs = []
    for e in (0, 1, 1, 2):
        for after in (0, 1):
            data, key = g.draw_panel(rng, e, 128)
            if after:
                data = g.extra(data, key[0])
            prior = g.kernel(*data[:2])["full"][1]
            packs.append((*features(data, prior), torch.tensor(key[1])))
    a, b, y = [torch.cat(v) for v in zip(*packs, strict=True)]
    return (a, b), y


def fit(rng, seed, modes=MODES):
    net, _, _, batches, main = core.foundation(seed, rng)
    base = backbone(net)
    x, y = training(rng)
    init = [
        core.v.vec(0.1 * rng.normal(size=s)) for s in ((8, 8), (8, 8), (8, 4), (4,))
    ]
    p = {m: learn(base, x, y, init, batches, m) for m in modes}
    return (base, p), core.check(net, main)


def predict(system, data):
    base, params = system
    out, info = g.infer(data)
    x = features(data, info[0])
    for m, p in params.items():
        ab = core.v.ABLATE if m in MODES[:3] else {"": (1, 1)}
        for k, s in ab.items():
            out[m + k] = torch.softmax(logits(base, x, p, m, s), 1).numpy()
    return out


def evaluate(rng, system, e, b=128):
    data, key = g.draw_panel(rng, e, b)
    pre = predict(system, data)
    post = predict(system, g.extra(data, key[0]))
    return g.score(pre, post, key, data[2])


def trial(seed):
    rng = np.random.default_rng(seed)
    system, gen = fit(rng, seed)
    return {"general": gen, "env": [evaluate(rng, system, i) for i in range(4)]}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(i) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
