"""Factorial ablation of history offsets with a fixed three-layer backbone."""

import json

import numpy as np
import rtm_repair_memodaydory_crestjay as z
import torch
from rtm_repair_memodaydory_crestjay import K, b, c, g, s, vec

SEEDS = range(49301001, 49301003)
STEPS = 96
MODES = ("free", "tie", "free_pair", "tie_pair", "center")
TRAIN = (
    (0.86, 0.38, 0.94, 0.83, 3, 1, 1),
    (0.92, 0.78, 0.87, 0.45, 1, 2, 2),
    (0.81, 0.71, 0.69, 0.65, 2, 1, 4),
    (0.89, 0.56, 0.97, 0.74, 3, 2, 1),
)
TEST = (
    (0.93, 0.42, 0.96, 0.92, 2, 2, 1),
    (0.91, 0.88, 0.94, 0.37, 1, 3, 3),
    (0.8, 0.63, 0.83, 0.6, 1, 2, 3),
    (0.88, 0.53, 0.95, 0.75, 3, 1, 4),
)


def law(row):
    a = np.array(row, dtype=float)
    a[4:] /= a[4:].sum()
    return a


def features(rng):
    data = []
    for spec in TRAIN:
        p = law(spec)
        f = s.fit(s.sample(rng, p, 1536)[0])[-1]
        obs, y = s.sample(rng, p, 512)
        side = rng.integers(2, size=len(y))
        row = np.arange(len(y))
        ids = K[g.encode(obs)]
        i = ids[row, side]
        j = ids[row, 1 - side]
        tab = np.stack([z.table(f, k)[0] for k in range(2)])
        data.append((i, tab[side, i, j], y[row, side] * obs[row, side, 0]))
    a, v, d = map(np.concatenate, zip(*data, strict=True))
    return torch.tensor(a), vec(v), vec(d)


def setup(seed, ids, data):
    net, head, theta, main, w, r = b.init(seed)
    for v in main:
        v.requires_grad_(True)
    opt = torch.optim.Adam(main, lr=0.015)
    x, y = data
    for idx in ids:
        opt.zero_grad(set_to_none=True)
        net.w[b.n.K] = b.expand(theta)
        b.losses(b.forward(net, x[idx]) @ head, y[idx]).backward()
        torch.nn.utils.clip_grad_norm_(main, 1.0)
        opt.step()
    opt.zero_grad(set_to_none=True)
    for v in main:
        v.requires_grad_(False)
    net.w[b.n.K] = b.expand(theta)
    return net, head, w[:1].repeat(1, 2) * 3, r[:, 0].clone()


def last(net, x, offset):
    a = torch.cat((x[:, :-1], x[:, -1:] + offset[:, None]), 1)
    return net.layer(net.layer(a, 1), 2)[:, -1]


def score(net, m, state, x, base, v):
    w, out = state
    d = (v if m.startswith("free") else v.sum(1, keepdim=True)) @ w
    y = last(net, x, d)
    if m.endswith("pair"):
        y = (y - last(net, x, -d)) / 2
    if m == "center":
        y = y - base
    return y @ out


def train(net, m, data, idx, w, out):
    params = (
        w.repeat(3 if m.startswith("free") else 1, 1).requires_grad_(),
        out.clone().requires_grad_(),
    )
    opt = torch.optim.Adam(params, lr=0.015)
    x, a, v, y = data
    for i in idx:
        opt.zero_grad(set_to_none=True)
        value = score(net, m, params, x[i], a[i], v[i])
        b.losses(value, y[i]).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return tuple(t.detach() for t in params)


def predict(net, x, base, models, coef, fit, side):
    ids = np.repeat(np.arange(32), 32)
    v = vec(z.table(fit, side)[0].reshape(-1, 3))

    def expand(y):
        t = c.expand(g.sign(y.numpy().reshape(32, 32)))
        return t.T if side else t

    result = {
        "linear": expand(v @ coef[0]),
        "output": expand(torch.cat([base[ids], v], 1) @ coef[1]),
    }
    audit = {}
    for m, state in models.items():

        def call(a, m=m, state=state):
            return score(net, m, state, x[ids], base[ids], a)

        y = call(v)
        neg = -y if m.endswith("pair") else call(-v)
        zero = score(net, m, state, x, base, torch.zeros((32, 3), dtype=x.dtype))
        result[m] = expand(y)
        result[m + "_neg"] = expand(neg)
        result[m + "_off"] = expand(zero[ids])
        audit[m] = [
            int((torch.sign(neg) != -torch.sign(y)).sum()),
            float(zero.abs().max()),
            float((y + neg).abs().max()),
        ]
    return result, audit


def trial(seed):
    rng = np.random.default_rng(seed)
    i, v, y = features(rng)
    ids = torch.randint(
        2048, (2, STEPS, 64), generator=torch.Generator().manual_seed(seed + 6000)
    )
    net, head, w, out = setup(seed, ids[0], c.general(rng, 2048))
    q, goal = c.general(rng, 1024)
    before = b.forward(net, q) @ head
    raw = c.tools(np.arange(32))
    x = net.layer(raw, 0)
    neutral = b.forward(net, raw)
    assert torch.equal(neutral, last(net, x, torch.zeros_like(neutral)))
    models = {m: train(net, m, (x[i], neutral[i], v, y), ids[1], w, out) for m in MODES}
    coef = c.fit_control((net, None, None, None), (raw[i], v, y))
    env = []
    for item in TEST:
        p = law(item)
        fit = s.fit(s.sample(rng, p, 1536)[0])[-1]
        t = s.exact(p)
        direct = s.rule(fit)
        a, au = predict(net, x, neutral, models, coef, fit, 0)
        d, du = predict(net, x, neutral, models, coef, fit, 1)
        choices = {k: (a[k], d[k]) for k in a}
        choices.update(direct=direct, own=s.rule(fit, True), oracle=s.rule(p))
        env.append(
            {
                "arms": {k: z.assess(t, *p0, direct) for k, p0 in choices.items()},
                "audit": [au, du],
            }
        )
    assert torch.equal(before, b.forward(net, q) @ head)
    return {
        "seed": seed,
        "env": env,
        "general": int((torch.sign(before) == goal).sum()),
        "bytes": neutral.numel() * neutral.element_size(),
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
