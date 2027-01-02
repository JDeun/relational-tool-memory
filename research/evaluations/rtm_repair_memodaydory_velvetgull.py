"""Internal and readout-only estimates of which event to verify."""

import json

import numpy as np
import rtm_repair_memodaydory_cobaltjay as g
import torch
from rtm_repair_memodaydory_eartheagle import STEPS, b, c, setup, vec

SEEDS = range(59801001, 59801003)
MODES = ("early", "middle", "output", "linear", "mlp")
ABLATE = {
    "": (1, 1),
    "_local": (1, 0),
    "_query": (0, 1),
    "_neg": (-1, -1),
    "_off": (0, 0),
}


def features(item):
    fields, tags = item
    n, t, x, _, _ = fields
    p, res = g.f.infer(fields)
    z = p.mean(0)
    m = z.sum(-1)
    m = m / m.sum()
    raw = 2.0 * ((np.r_[x, t[:1]][:, None] >> np.arange(8)) & 1) - 1
    raw[:, n:] = 0
    local = np.column_stack(
        (np.eye(4)[tags], res, g.f.s.sizes(n)[x] / n, m[1:], np.ones(8))
    )
    summary = np.r_[local.mean(0), m[0]]
    return raw, local, summary, z


def prepare(net, data):
    x, u, v, z = map(np.stack, zip(*(features(i) for i in data), strict=True))
    h = net.layer(vec(x), 0)
    k = net.layer(h, 1)
    return (h, k, net.layer(k, 2)), vec(u), vec(v), vec(z)


def state(net, pack, idx, mode, params, scale=(1, 1)):
    cache, u, v, _ = pack
    w, a, r, s, offset = params
    l = scale[0] * (u[idx] @ w)
    q = scale[1] * (v[idx] @ a)
    h = torch.cat((l, q[:, None]), 1)
    if mode == "mlp":
        h = torch.tanh(h)
    elif mode != "linear":
        j = {"early": 0, "middle": 1, "output": 2}[mode]
        h = h + cache[j][idx]
        for i in range(j + 1, 3):
            h = net.layer(h, i)
    pos = 3 * torch.tanh((h[:, :-1] @ r) / 3)
    clean = 3 * torch.tanh((h[:, -1] @ s + offset) / 3)
    return h, torch.cat([torch.exp(clean[:, None]), torch.softmax(pos, 1)], 1)


def predict(net, pack, idx, mode, params, scale=(1, 1)):
    _, prior = state(net, pack, idx, mode, params, scale)
    p = pack[-1][idx] * prior[:, :, None]
    return p / p.sum((1, 2), keepdim=True)


def loss(p, ix, y, joint):
    a = p.sum(-1).gather(1, ix + 1)
    if joint:
        mass = torch.where(y.any(1), (y * a).sum(1), 1 - a.sum(1))
    else:
        mass = torch.where(y, a, 1 - a)
    return -mass.clamp_min(1.0e-14).log().mean()


def train(net, pack, ix, y, init, batches, mode, joint):
    params = [x.clone().requires_grad_() for x in init]
    opt = torch.optim.Adam(params, lr=0.012)
    for i in batches:
        opt.zero_grad(set_to_none=True)
        p = predict(net, pack, i, mode, params)
        obj = loss(p, ix[i], y[i], joint)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return [x.detach() for x in params]


def fit(seed, rng, joint=False, count=768, steps=128, modes=MODES):
    gen = torch.Generator().manual_seed(seed + 6000)
    ids = torch.randint(2048, (STEPS, 64), generator=gen)
    net, head, _, _ = setup(seed, ids, c.general(rng, 2048))
    q, y0 = c.general(rng, 1024)
    before = b.forward(net, q) @ head
    data, ix, y = g.training(rng, count)
    learn = g.histogram(data, ix, y)
    pack = prepare(net, data)
    init = [
        0.08 * torch.randn(shape, generator=gen, dtype=q.dtype)
        for shape in ((8, 8), (9, 8), (8,), (8,), (1,))
    ]
    batches = torch.randint(count, (steps, 64), generator=gen)
    models = {
        mode: train(
            net, pack, torch.tensor(ix), torch.tensor(y), init, batches, mode, joint
        )
        for mode in modes
    }
    assert torch.equal(before, b.forward(net, q) @ head)
    return (net, models, learn), int((before.sign() == y0).sum())


def systems(system, data):
    net, models, learn = system
    pack = prepare(net, data)
    out = g.fixed(data, pack[-1].numpy(), learn)
    for k, params in models.items():
        ab = ABLATE if k in ("early", "middle") else {"": (1, 1)}
        for suffix, scale in ab.items():
            out[k + suffix] = predict(
                net, pack, torch.arange(len(data)), k, params, scale
            ).numpy()
    return out


def trial(seed, joint=False):
    rng = np.random.default_rng(seed)
    system, gen = fit(seed, rng, joint)

    def evaluate(e):
        data, meta = zip(*(g.generate(rng, e) for _ in range(128)), strict=True)
        return g.grade(systems(system, data), meta)

    return {"seed": seed, "general": gen, "env": [evaluate(e) for e in g.ENV]}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(i) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
