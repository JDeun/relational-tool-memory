"""A compact recurrent trust cell, on its own and at residual sites."""

import json

import numpy as np
import rtm_repair_memodaydory_coastkite as core
import rtm_repair_memodaydory_tuftedchough as t
import torch

SEEDS = range(65201001, 65201003)
MODES = ("early", "middle", "split", "output", "cell", "sum")


def features(data):
    x, y, target = data
    _, _, _, mass = t.prior(data)
    w = mass.sum(1)
    w /= w.sum(1, keepdims=True)
    u = 1 - 2 * t.RULE.T[target]
    v = 1 - 2 * t.RULE.T[x[:, 16:]]
    a = (u * w).sum(1)
    b = (v * w[:, None]).sum(2)
    c = (v * (w * u)[:, None]).sum(2)
    ysign = 1 - 2 * y[:, 16:]
    old = np.column_stack((a, abs(a), w.max(1), np.ones(len(w))))
    extra = np.broadcast_to(np.arange(b.shape[1]) == 6, b.shape)
    ev = np.stack(
        [
            b,
            c,
            ysign,
            b * ysign,
            c * ysign,
            np.broadcast_to(a[:, None], b.shape),
            extra,
            np.ones_like(b),
        ],
        2,
    )
    z = np.zeros((len(w), 7, 8))
    z[:, : b.shape[1]] = ev
    return core.v.vec(z), core.v.vec(old)


def backbone(net):
    x = core.v.vec(np.eye(8)[None, :2])
    a = net.layer(x, 0)
    b = net.layer(a, 1)
    return net, (a, b, net.layer(b, 2))


def cell(x, params, pooled):
    a, g, w, u, h, _, _, _ = params
    m = torch.tanh(x @ a)
    r = x @ g
    if pooled:
        return (m * torch.sigmoid(-r)).sum(1)
    state = torch.zeros_like(m[:, 0])
    for j in range(7):
        keep = torch.sigmoid(r[:, j] + state @ w + h)
        nxt = keep * state + (1 - keep) * torch.tanh(m[:, j] + state @ u)
        state = torch.where(x[:, j, 7:] > 0, nxt, state)
    return state


def logits(base, pack, p, mode, scale=(1, 1)):
    net, cache = base
    events, relation = pack
    z = cell(events, p, mode == "sum") * scale[0]
    q = (relation @ p[5]) * scale[1]
    if mode in ("cell", "sum"):
        s = q + z
    elif mode == "output":
        s = cache[2][:, -1] + q + z
    else:
        a = torch.stack((q, q), 1)
        b = torch.stack((z, z), 1)
        if mode == "early":
            y = net.layer(cache[0] + a + b, 1)
        elif mode == "middle":
            y = cache[1] + a + b
        else:
            assert mode == "split"
            y = net.layer(cache[0] + a, 1) + b
        s = net.layer(y, 2)[:, -1]
    return s @ p[6] + p[7]


def train_data(rng):
    rows = []
    for e in (0, 1, 1, 2):
        for after in (False, True):
            d, key = t.panel(rng, e, 128)
            if after:
                d = t.extra(d, key[0])
            rows.append((*features(d), torch.tensor(key[1])))
    return [torch.cat(v) for v in zip(*rows, strict=True)]


def learn(base, init, batches, train, mode):
    a, b, y = train
    p = [x.clone().requires_grad_() for x in init]
    opt = torch.optim.Adam(p, lr=0.025)
    for i in batches:
        opt.zero_grad(set_to_none=True)
        scores = logits(base, (a[i], b[i]), p, mode)
        loss = torch.nn.functional.cross_entropy(scores, y[i])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(p, 1.0)
        opt.step()
    return [v.detach() for v in p]


def fit(seed, rng, modes=MODES):
    net, _, _, batches, main = core.foundation(seed, rng)
    base = backbone(net)
    train = train_data(rng)
    init = [
        core.v.vec(rng.normal(0.0, 0.12, size=shape))
        for shape in [(8, 8)] * 4 + [(8,), (4, 8), (8, 4), (4,)]
    ]
    params = {m: learn(base, init, batches, train, m) for m in modes}
    return (base, params), core.check(net, main)


def predict(system, data):
    base, p = system
    x = features(data)
    out = t.models(data)
    for m, v in p.items():
        ab = core.v.ABLATE if m in MODES[:3] else {"": (1, 1)}
        for suffix, scale in ab.items():
            out[m + suffix] = torch.softmax(logits(base, x, v, m, scale), 1).numpy()
    return out


def evaluate(system, rng, e):
    d, key = t.panel(rng, e, 128)
    pre = predict(system, d)
    post = predict(system, t.extra(d, key[0]))
    return t.score(key, pre, post)


def trial(seed):
    rng = np.random.default_rng(seed)
    system, general = fit(seed, rng)
    return {"general": general, "env": [evaluate(system, rng, e) for e in range(4)]}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(i) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
