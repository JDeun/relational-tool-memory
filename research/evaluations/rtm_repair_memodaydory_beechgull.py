"""Query-conditioned retrieval from anonymous devices with a three-way trust simplex."""

import json

import numpy as np
import rtm_repair_memodaydory_driftlark as d
import torch
from rtm_repair_memodaydory_driftlark import b, c, h, m, vec

SEEDS = range(56401001, 56401003)


def site(rng, env, shift, count, train=False):
    past = m.support(rng, m.oldlaw(env, shift))
    p = (m.MAT.T @ m.prior(past)["site"]).ravel()
    pool = np.stack((p, np.full(6, 1 / 6), p[::-1]))
    logs = past.reshape(12, 15)
    logs = logs - logs.mean(1, keepdims=True)
    for _ in range(count):
        data, key = h.scene(rng, env)
        row, arms = d.pack(data, past, train)
        ll = row[2] - np.log((p + 1 / 6) / 2)
        hyp = pool * np.exp(ll - ll.max())
        if not train:
            for k, w in [("reverse", np.array([0.5, 0, 0.5])), ("flat", np.ones(3))]:
                prob = w @ hyp
                arms[k] = np.einsum("i,iajk->ajk", prob / prob.sum(), row[-1])
        yield (row, logs, hyp), (arms, key)


def build(rng):
    for _ in range(128):
        env = int(rng.integers(4, 6)), rng.random(), rng.uniform(0.03, 0.22)
        yield from site(rng, env, rng.random() < 0.5, 6, True)


def prep(net, data, scale=None):
    inputs, history, mass = zip(*data, strict=True)
    (cache, x, _, rows), scale = d.prep(net, inputs, scale)
    return (cache, x, vec(np.stack(history)), vec(np.stack(mass)), rows), scale


def forward(net, pack, idx, mode, params, sign=1):
    cache, x, history, mass, _ = pack
    w, k, r, lb, bias = params
    if mode == "linear":
        logits = x[idx] @ lb + bias
    else:
        q = x[idx] @ w
        z = torch.tanh(history[idx] @ k)
        att = torch.softmax((z * q[:, None]).sum(2) / 8**0.5, 1)
        update = sign * (q + (att[:, :, None] * z).sum(1))
        if mode == "mlp":
            state = torch.tanh(update)
        elif mode == "output":
            state = cache[2][idx] + update
        else:
            j = int(mode == "middle")
            a = cache[j][idx]
            a = torch.cat([a[:, :-1], a[:, -1:] + update[:, None]], 1)
            for i in range(j + 1, 3):
                a = net.layer(a, i)
            state = a[:, -1]
        logits = state @ r + bias
    prob = (torch.softmax(logits, 1)[:, :, None] * mass[idx]).sum(1)
    return prob / prob.sum(1, keepdims=True), logits


def learn(net, pack, truth, batches, mode, init):
    params = [v.clone().requires_grad_() for v in init]
    opt = torch.optim.Adam(params, lr=0.008)
    for idx in batches:
        opt.zero_grad(set_to_none=True)
        prob, logits = forward(net, pack, idx, mode, params)
        loss = (
            -(prob * truth[idx]).sum(1).clamp_min(1e-15).log().mean()
            + 0.001 * logits.square().mean()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return [v.detach() for v in params]


def fit(seed, rng, steps=128, source=build):
    g = torch.Generator().manual_seed(seed + 6000)
    idx = torch.randint(2048, (d.STEPS, 64), generator=g)
    net, head, _, _ = d.setup(seed, idx, c.general(rng, 2048))
    q, y = c.general(rng, 1024)
    before = b.forward(net, q) @ head
    data, meta = zip(*source(rng), strict=True)
    pack, scale = prep(net, data)
    labels = [key[0] for _, key in meta]
    truth = vec(pack[-1][:, :, 0].sum(2)[np.arange(len(labels)), :, labels])
    dim = pack[1].shape[1]
    init = [
        0.045 * torch.randn(s, dtype=pack[1].dtype, generator=g)
        for s in ((dim, 8), (15, 8), (8, 3), (dim, 3), (3,))
    ]
    batches = torch.randint(len(data), (steps, 64), generator=g)
    models = {k: learn(net, pack, truth, batches, k, init) for k in d.MODES}
    assert torch.equal(before, b.forward(net, q) @ head)
    return (net, models, scale), int((before.sign() == y).sum())


def evaluate(system, samples):
    net, models, scale = system
    data, meta = zip(*samples, strict=True)
    bundle, _ = prep(net, data, scale)
    keys = torch.arange(len(data))
    out = {}
    for k, params in models.items():
        for sign in (1, 0, -1) if k in ("early", "middle") else (1,):
            post = forward(net, bundle, keys, k, params, sign)[0].numpy()
            name = k + {1: "", 0: "_off", -1: "_neg"}[sign]
            out[name] = np.einsum("ni,niajk->najk", post, bundle[-1])
    return [
        h.assess({**arms, **{k: z[i] for k, z in out.items()}}, key)
        for i, (arms, key) in enumerate(meta)
    ]


def trial(seed):
    rng = np.random.default_rng(seed)
    system, gen = fit(seed, rng)

    def test(env, change):
        samples = [r for _ in range(8) for r in site(rng, env, change, 12)]
        return h.average(evaluate(system, samples))

    return {
        "seed": seed,
        "general": gen,
        "env": [[test(e, k) for e in h.TEST] for k in (0, 1)],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
