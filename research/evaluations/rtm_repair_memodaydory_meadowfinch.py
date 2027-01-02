"""Residual risk targeting for conditional measurement selection in a frozen surrogate."""

import json

import numpy as np
import rtm_repair_memodaydory_flashpetrel as f
import torch
from rtm_repair_memodaydory_eartheagle import STEPS, b, c, setup, vec
from rtm_repair_memodaydory_flashpetrel import o

SEEDS = range(53801001, 53801003)
MODES = ("early", "middle", "output", "linear", "mlp")


def features(est, n):
    m, z = est
    base, gain = f.gains(est)
    probs = o.normalize(m)
    tests = z[:, :, 1, :].sum(2) / m.sum(1, keepdims=True)
    hits = np.concatenate(
        (base[:, :, None], base[:, :, None] + gain), axis=2
    ).transpose(1, 0, 2)
    x = np.column_stack(
        [
            2 * o.BITS - 1,
            probs,
            hits.reshape(16, 10),
            tests,
            tests * (1 - tests),
            1 - (probs**2).sum(1),
            np.full(16, n / 192),
        ]
    )
    return x, 1 - hits


def synth(rng):
    n = int(rng.choice((48, 192)))
    prior = rng.dirichlet(np.full(16, rng.uniform(0.08, 1.3)))
    true = prior, rng.uniform(0.04, 0.25, 4)
    y = o.calibrate(rng, true, n)
    e = o.estimate(y)
    est = o.tables([(1.0, o.em(o.likelihood(y, e), False), e)])
    return est, o.tables([(1.0, *true)]), n


def trainset(rng, make=synth, count=128):
    rows = []
    for _ in range(count):
        est, t, n = make(rng)
        x, loss = features(est, n)
        goal = 1 - f.effects(f.decisions(est), t)[:, :, :, 0].transpose(1, 0, 2)
        ids = rng.choice(16, 16, p=t[0].sum(1))
        rows.append((ids, x[ids], (goal - loss)[ids].reshape(16, -1)))
    ids, x, y = map(np.concatenate, zip(*rows, strict=True))
    center = x.mean(0)
    scale = np.maximum(0.08, x.std(0))
    return (torch.tensor(ids), vec((x - center) / scale), vec(10 * y)), (center, scale)


def context(net):
    raw = vec(np.zeros((16, 9, 8)))
    raw[:, :4, 0] = vec(2 * o.BITS - 1)
    raw[:, :4, 1:5] = vec(np.eye(4))
    raw[:, -1, :4] = vec(2 * o.BITS - 1)
    raw[:, -1, 7] = 1
    h = net.layer(raw, 0)
    return h, net.layer(h, 1), b.forward(net, raw)


def forward(mode, net, cache, keys, x, params, sign=1):
    w, r, lb, bias = params
    if mode == "linear":
        return x @ lb + bias
    d = (x @ w) * sign
    if mode == "mlp":
        state = torch.tanh(d)
    elif mode == "output":
        state = cache[2][keys] + d
    else:
        j = int(mode == "middle")
        z = cache[j][keys]
        z = torch.cat([z[:, :-1], z[:, -1:] + d[:, None]], 1)
        for i in range(1 + j, 3):
            z = net.layer(z, i)
        state = z[:, -1]
    return state @ r + bias


def learn(net, cache, data, steps, mode, init):
    params = [a.clone().requires_grad_() for a in init]
    opt = torch.optim.Adam(params, lr=0.012)
    ids, v, target = data
    for idx in steps:
        opt.zero_grad(set_to_none=True)
        pred = forward(mode, net, cache, ids[idx], v[idx], params)
        loss = (pred - target[idx]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return [p.detach() for p in params]


def setup_all(seed, rng, data):
    g = torch.Generator().manual_seed(seed + 6000)
    idx = torch.randint(2048, (STEPS, 64), generator=g)
    net, head, _, _ = setup(seed, idx, c.general(rng, 2048))
    q, y = c.general(rng, 1024)
    before = b.forward(net, q) @ head
    cache = context(net)
    dim = data[1].shape[1]
    init = [
        0.045 * torch.randn(s, dtype=cache[0].dtype, generator=g)
        for s in ((dim, 8), (8, 10), (dim, 10), (10,))
    ]
    steps = torch.randint(len(data[0]), (128, 64), generator=g)
    models = {k: learn(net, cache, data, steps, k, init) for k in MODES}
    assert torch.equal(before, b.forward(net, q) @ head)
    return (net, cache, models), int((before.sign() == y).sum())


def policy(bundle, scale, est, n, ids):
    net, cache, models = bundle
    x, loss = features(est, n)
    v = vec((x - scale[0]) / scale[1])
    keys = torch.arange(16)
    plans = {}
    for k, params in models.items():
        signs = (1, 0, -1) if k in ("early", "middle") else (1,)
        for sign in signs:
            a = (
                forward(k, net, cache, keys, v, params, sign).numpy().reshape(16, 2, 5)
                / 10
            )
            risk = (loss + a).transpose(1, 0, 2)
            name = k + {1: "", 0: "_off", -1: "_neg"}[sign]
            plans[name] = f.allocate(risk[:, :, :1] - risk[:, :, 1:], ids)
    return plans


def score(arms, true, ids, plans):
    basic = {k: f.allocate(f.gains(t)[1], ids) for k, t in arms.items()}
    basic["oracle"] = f.allocate(f.gains(true)[1], ids)
    ref = basic["joint"]
    ret = {}
    cache = {
        k: f.effects(f.decisions(t), true) for k, t in {**arms, "oracle": true}.items()
    }
    for k, p in {**plans, **basic}.items():
        tab = cache.get(k, cache["joint"])
        own = f.measure(tab, ids, p)
        frozen = f.measure(tab, ids, ref)
        change = np.mean(p != ref, axis=(1, 2))
        ret[k] = np.column_stack((own, frozen[:, 0], change))
    return ret


def group(rng, bundle, scale, i, n, count=4):
    rows = []
    for _ in range(count):
        arms, true = o.fixture(rng, i, n)
        ids = f.draw(rng, true)
        plans = policy(bundle, scale, arms["joint"], n, ids)
        rows.append(score(arms, true, ids, plans))
    return {k: np.mean([t[k] for t in rows], 0).round(10).tolist() for k in rows[0]}


def trial(seed):
    rng = np.random.default_rng(seed)
    data, scale = trainset(rng)
    bundle, gen = setup_all(seed, rng, data)
    return {
        "seed": seed,
        "general": gen,
        "env": [[group(rng, bundle, scale, i, n) for i in range(4)] for n in (48, 192)],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
