"""Matched histories, learned change hypotheses and actions for all residual sites."""

import json

import numpy as np
import rtm_repair_memodaydory_coastkite as core
import rtm_repair_memodaydory_hollyswift as h
import torch

SEEDS = range(66201001, 66201003)
MODES = ("early", "middle", "split", "output", "direct", "mlp")
c, g = h.c, h.g
vec = core.v.vec


def events(o, k):
    out = np.zeros((len(k), 8, 8))
    for j in h.t.LENGTH:
        i = np.flatnonzero(k == j)
        if not len(i):
            continue
        gap, service, bit = o.events[i, :j].transpose(2, 0, 1)
        s = bit * 2.0 - 1
        out[i, :j] = np.stack(
            [
                gap,
                service,
                s,
                s * gap,
                s * service,
                gap * service,
                s * gap * service,
                np.ones_like(s),
            ],
            2,
        )
    return vec(out)


def features(o, k, p, observed=None):
    x = h.features(o)
    f = h.family(o)
    sign = 1 - 2 * np.take_along_axis(p @ c.BITS, f, axis=1)
    relation = np.column_stack(
        [x.reshape(len(k), 10), f * 2 - 1, p, sign, sign * x[:, :, 0]]
    )
    probe = np.zeros((len(k), 4))
    if observed is not None:
        a, y = observed
        probe[np.arange(len(k)), 2 * a + y] = 1.0
    return events(o, k), vec(probe), vec(relation)


def recurrent(ev, p):
    value = torch.tanh(ev @ p[0])
    update = ev @ p[1]
    state = torch.zeros_like(value[:, 0])
    for j in range(8):
        keep = torch.sigmoid(update[:, j] + state @ p[2])
        v = keep * state + (1 - keep) * value[:, j]
        state = torch.where(ev[:, j, 7:] > 0, v, state)
    return state


def backbone(net):
    x = vec(np.eye(8)[None, :3])
    a = net.layer(x, 0)
    b = net.layer(a, 1)
    return net, (a, b, net.layer(b, 2))


def hidden(base, pack, p, mode, scale=(1, 1)):
    net, cache = base
    ev, obs, rel = pack
    v = scale[0] * recurrent(ev, p)
    z = scale[0] * (obs @ p[3])
    q = scale[1] * (rel @ p[4])
    summary = v + z + q
    if mode == "direct":
        return summary
    if mode == "mlp":
        return torch.tanh(summary)
    if mode == "output":
        return cache[2][:, -1] + summary
    a = torch.stack((v, z, v + z), 1)
    b = torch.stack((q, q, q), 1)
    if mode == "early":
        u = net.layer(cache[0] + a + b, 1)
    elif mode == "middle":
        u = cache[1] + a + b
    else:
        assert mode == "split"
        u = net.layer(cache[0] + b, 1) + a
    return net.layer(u, 2)[:, -1]


def logits(base, x, p, m, scale=(1, 1)):
    return hidden(base, x, p, m, scale) @ p[5] + p[6]


def train_data(system, rng):
    rows = []
    for e in (0, 1, 1, 2):
        for after in (False, True):
            o, z = g.panel(rng, e, 128)
            k, j = h.read(system, o, "corrected")
            if after:
                a, y, p = c.act(o, z, j)
                pack = features(o, k, p, (a, y))
            else:
                pack = features(o, k, j.sum(2).mean(1))
            rows.append((*pack, torch.tensor(g.target(o, z) @ np.array([2, 1]))))
    return [torch.cat(x) for x in zip(*rows, strict=True)]


def learn(base, init, train, batches, m):
    p = [x.clone().requires_grad_() for x in init]
    opt = torch.optim.Adam(p, lr=0.022)
    *x, y = train
    for i in batches:
        opt.zero_grad(set_to_none=True)
        scores = logits(base, [t[i] for t in x], p, m)
        loss = torch.nn.functional.cross_entropy(scores, y[i])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(p, 1.0)
        opt.step()
    return [x.detach() for x in p]


def fit(rng, seed, modes=MODES):
    system = h.fit(rng)
    net, _, _, batches, main = core.foundation(seed, rng)
    base = backbone(net)
    init = [
        vec(rng.normal(0, 0.13, size=s))
        for s in [(8, 8)] * 3 + [(4, 8), (20, 8), (8, 4), (4,)]
    ]
    train = train_data(system, rng)
    bank = {m: learn(base, init, train, batches, m) for m in modes}
    return (system, base, bank), core.check(net, main)


def predict(model, o, k, p, obs=None):
    system, base, bank = model
    x = features(o, k, p, obs)
    out = {name: h.blend(v, p) for name, v in h.links(o, system[2]).items()}
    for m, w in bank.items():
        for suffix, s in (core.v.ABLATE if m in MODES[:3] else {"": (1, 1)}).items():
            out[m + suffix] = torch.softmax(logits(base, x, w, m, s), 1).numpy()
    return out


def compare(key, pre, post):
    truth = np.column_stack((c.BITS[key], key))
    out = {}
    for arm, v in pre.items():
        a = c.decide(v) == truth
        b = c.decide(post[arm]) == truth
        out[arm] = np.r_[a.sum(0), b.sum(0), (b & ~a).sum(0), (a & ~b).sum(0)].tolist()
    return out


def evaluate(model, rng, e, b=128):
    o, z = g.panel(rng, e, b)
    k, j = h.read(model[0], o, "corrected")
    pre = predict(model, o, k, j.sum(2).mean(1))
    a, y, p = c.act(o, z, j)
    post = predict(model, o, k, p, (a, y))
    return compare(g.target(o, z) @ np.array([2, 1]), pre, post)


def trial(seed):
    rng = np.random.default_rng(seed)
    model, general = fit(rng, seed)
    return {"general": general, "env": [evaluate(model, rng, e) for e in range(4)]}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
