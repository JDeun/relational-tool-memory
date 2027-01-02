"""Condition the distribution of record, present and later causes by an internal write."""

import json

import numpy as np
import rtm_repair_memodaydory_gladejay as g
import rtm_repair_memodaydory_velvetgull as v
import torch

SEEDS = range(62201001, 62201003)
MODES = ("early", "middle", "linear", "mlp", "output")


def inputs(net):
    x = 2.0 * g.SIG - 1
    token = np.zeros((8, 4, 8))
    token[:, :3, :3] = np.eye(3)
    token[:, :3, 3] = x
    token[:, 3, 4:7] = x
    token[:, 3, 7] = 1.0
    a = net.layer(v.vec(token), 0)
    b = net.layer(a, 1)
    triples = x * x[:, [1, 2, 0]]
    query = np.column_stack([x, triples, np.ones(8)])
    local = np.concatenate(
        (
            token[:, :3],
            np.eye(3)[None] * x[:, :, None],
            np.eye(3)[None] * triples[:, :, None],
        ),
        2,
    )
    return (a, b, net.layer(b, 2)), v.vec(local), v.vec(query)


def hidden(net, pack, params, mode, scale):
    cache, ev, summary = pack
    w, u, _, _ = params
    rows = scale[0] * (ev @ w)
    q = scale[1] * (summary @ u)
    if mode in ("linear", "mlp"):
        state = rows.mean(1) + q
        return state if mode == "linear" else torch.tanh(state)
    pos = {"early": 0, "middle": 1, "output": 2}[mode]
    if pos == 2:
        return cache[2][:, -1] + q + rows.mean(1)
    h = cache[pos] + torch.cat((rows, q[:, None]), 1)
    for i in range(pos + 1, 3):
        h = net.layer(h, i)
    return h[:, -1]


def logits(net, pack, params, mode, scale=(1, 1)):
    return hidden(net, pack, params, mode, scale) @ params[2] + params[3]


def learn(net, pack, init, x, y, batches, mode):
    params = [p.clone().requires_grad_() for p in init]
    opt = torch.optim.Adam(params, lr=0.025)
    for i in batches:
        opt.zero_grad(set_to_none=True)
        raw = logits(net, pack, params, mode)
        loss = torch.nn.functional.cross_entropy(raw[x[i]], y[i])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return [p.detach() for p in params]


def foundation(seed, rng, steps=128):
    gen = torch.Generator().manual_seed(seed + 6000)
    ids = torch.randint(2048, (v.STEPS, 64), generator=gen)
    net, head, _, _ = v.setup(seed, ids, v.c.general(rng, 2048))
    q, y0 = v.c.general(rng, 1024)
    before = v.b.forward(net, q) @ head
    init = [
        0.11 * torch.randn(shape, generator=gen, dtype=q.dtype)
        for shape in ((14, 8), (7, 8), (8, 8), (8,))
    ]
    batches = torch.randint(1024, (steps, 64), generator=gen)
    return net, inputs(net), init, batches, (head, q, y0, before)


def check(net, main):
    head, q, y, before = main
    assert torch.equal(before, v.b.forward(net, q) @ head)
    return int((before.sign() == y).sum())


def fit(seed, rng):
    net, pack, init, batches, main = foundation(seed, rng)
    x, y = g.archive(rng, 1024)
    ix = torch.tensor(x @ g.CODES)
    tags = torch.tensor(g.ID[y @ g.CODES])
    out = g.baselines(x, y)
    for k in MODES:
        p = learn(net, pack, init, ix, tags, batches, k)
        for suffix, scale in (v.ABLATE if k in MODES[:2] else {"": (1, 1)}).items():
            out[k + suffix] = torch.softmax(logits(net, pack, p, k, scale), 1).numpy()
    return out, check(net, main)


def test(rng, models, e):
    (x, z), key = g.panel(rng, e)
    return g.evaluate(z, key, {k: p[x @ g.CODES] for k, p in models.items()})


def trial(seed):
    rng = np.random.default_rng(seed)
    models, gen = fit(seed, rng)
    return {
        "seed": seed,
        "general": gen,
        "env": [test(rng, models, e) for e in range(4)],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(i) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
