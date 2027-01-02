"""Optimize expected intervention reward without supervising actions or hidden causes."""

import json

import numpy as np
import rtm_repair_memodaydory_moorlinnet as m
import torch
from rtm_repair_memodaydory_eartheagle import STEPS, b, c, setup, vec

SEEDS = range(53001001, 53001003)
MODES = ("hidden", "output", "linear", "mlp")


def prep(batch):
    info = []
    gain = []
    keys = []
    for fit, _ in batch:
        f = m.first(fit)
        mass = m.evidence(fit, f)[0]
        info.append(
            np.column_stack(
                [mass / mass.sum(1, keepdims=True), np.tile(fit[1].ravel(), (2, 1))]
            )
        )
        gain.append(m.values(fit, f))
        keys.extend([2 * f, 2 * f + 1])
    return vec(2 * np.vstack(info) - 1), vec(np.vstack(gain)), torch.tensor(keys)


def context(net):
    raw = vec(np.zeros((6, 9, 8)))
    raw[:, -1, 0] = 1
    raw[:, -1, 1:4] = vec(np.repeat(np.eye(3), 2, axis=0))
    raw[:, -1, 4] = vec(np.tile([-1, 1], 3))
    return net.layer(raw, 0)


def call(net, mode, x, v, params):
    w, r, h = params
    if mode == "linear":
        return v @ h
    if mode == "mlp":
        return torch.tanh(v @ w) @ r
    o = v @ w
    if mode == "hidden":
        x = torch.cat((x[:, :-1], x[:, -1:] + o[:, None]), dim=1)
    z = net.layer(x, 1)[:, -1]
    if mode == "output":
        z = z + o
    return z @ r


def learn(net, x, mode, data, idx, init):
    v, goals, keys = data
    params = [q.clone().requires_grad_() for q in init]
    opt = torch.optim.Adam(params, lr=0.03)
    for ix in idx:
        opt.zero_grad(set_to_none=True)
        logits = call(net, mode, x[keys[ix]], v[ix], params)
        loss = -(torch.softmax(logits, 1) * goals[ix]).sum(1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1)
        opt.step()
    return [p.detach() for p in params]


def measure(net, x, models, batch):
    v, _, keys = prep(batch)
    decisions = {}
    for mode, params in models.items():
        for tag, sign in (
            [("hidden", 1), ("off", 0), ("negative", -1)]
            if mode == "hidden"
            else [(mode, 1)]
        ):
            decisions[tag] = (
                call(net, mode, x[keys], v * sign, params)
                .argmax(1)
                .numpy()
                .reshape(-1, 2)
            )
    decisions["direct"] = np.stack(
        [m.values(s, m.first(s)).argmax(1) for s, _ in batch]
    )
    ans = {}
    for tag, actions in decisions.items():
        ans[tag] = (
            np.mean(
                [
                    m.score(t, s, m.first(s), a)
                    for (s, t), a in zip(batch, actions, strict=True)
                ],
                axis=0,
            )
            .round(10)
            .tolist()
        )
    return ans


def trial(seed):
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed + 6000)
    train = [
        m.history(
            rng,
            (rng.uniform(0.30, 0.90), rng.uniform(0.52, 0.98, size=3)),
            (8, 64)[i % 2],
        )
        for i in range(1024)
    ]
    net, head, _, _ = setup(
        seed, torch.randint(2048, (STEPS, 64), generator=g), c.general(rng, 2048)
    )
    q, goal = c.general(rng, 1024)
    before = b.forward(net, q) @ head
    x = context(net)
    init = [
        torch.randn(shape, dtype=x.dtype, generator=g) * 0.15
        for shape in [(12, 8), (8, 6), (12, 6)]
    ]
    data = prep(train)
    idx = torch.randint(2048, (128, 64), generator=g)
    models = {mode: learn(net, x, mode, data, idx, init) for mode in MODES}
    env = [
        [
            measure(net, x, models, [m.history(rng, law, n) for _ in range(32)])
            for law in m.LAWS
        ]
        for n in (8, 64)
    ]
    assert torch.equal(before, b.forward(net, q) @ head)
    return {"seed": seed, "general": int((before.sign() == goal).sum()), "env": env}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
