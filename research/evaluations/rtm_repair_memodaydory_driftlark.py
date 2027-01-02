"""Learn a site-to-query correction through an internal residual or a direct head."""

import json

import numpy as np
import rtm_repair_memodaydory_maplehawk as m
import torch
from rtm_repair_memodaydory_eartheagle import STEPS, b, c, setup, vec
from rtm_repair_memodaydory_meadowfinch import MODES, forward

h = m.h
SEEDS = range(56001001, 56001003)


def pack(data, past, train=False):
    n, t, scan, a, y = data
    raw = np.zeros((9, 8))
    values = np.r_[a, t[1:], t[0]]
    raw[:, :n] = 2 * ((values[:, None] >> np.arange(n)) & 1) - 1
    raw[6:8, 6:8] = np.eye(2)
    raw[8, 6:8] = 1
    if train:
        z = h.basis(data, m.RATE)
        arms = None
    else:
        z, arms = m.inputs(data, past)
    j = z.reshape(6, 6, 2, 4)
    lik = j[:, 0].sum((1, 2))
    prior = (m.MAT.T @ m.prior(past)["reset"]).ravel()
    base = np.log(lik * prior)
    rows = j / lik[:, None, None, None]
    votes = rows[:, 0].sum(1)
    x = np.r_[
        n,
        np.mean(y),
        np.log(prior),
        np.log(lik) + len(scan) * np.log(2),
        past.sum(0).ravel() + len(scan) * len(past) * np.log(2),
        np.std(past, 0).ravel(),
        votes.ravel(),
        m.soft(base) @ votes,
    ]
    return (raw, x, base, rows), arms


def site(rng, env, shift, count, train=False):
    past = m.support(rng, m.oldlaw(env, shift))
    for _ in range(count):
        data, key = h.scene(rng, env)
        items, arms = pack(data, past, train)
        yield items, (arms, key)


def build(rng):
    for _ in range(128):
        env = int(rng.integers(4, 6)), rng.random(), rng.uniform(0.03, 0.22)
        yield from site(rng, env, rng.random() < 0.5, 6, True)


def prep(net, data, scale=None):
    raw, x, base, joint = map(np.stack, zip(*data, strict=True))
    q = vec(raw)
    first = net.layer(q, 0)
    cache = first, net.layer(first, 1), b.forward(net, q)
    x = np.column_stack([x, cache[2].numpy()])
    if scale is None:
        scale = x.mean(0), np.maximum(0.05, x.std(0))
    return (cache, vec((x - scale[0]) / scale[1]), vec(base), joint), scale


def weight(net, bundle, idx, mode, params, sign=1):
    cache, x, base, _ = bundle
    logits = forward(mode, net, cache, idx, x[idx], params, sign)
    return torch.softmax(base[idx] + 2 * torch.tanh(0.5 * logits), 1)


def learn(net, bundle, labels, steps, mode, init):
    params = [w.clone().requires_grad_() for w in init]
    opt = torch.optim.Adam(params, lr=0.008)
    truth = vec(bundle[-1][:, :, 0].sum(2)[np.arange(len(labels)), :, labels])
    for idx in steps:
        opt.zero_grad(set_to_none=True)
        prob = weight(net, bundle, idx, mode, params)
        loss = -(prob * truth[idx]).sum(1).clamp_min(1e-15).log().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return [w.detach() for w in params]


def fit(seed, rng, steps=128, source=build):
    g = torch.Generator().manual_seed(seed + 6000)
    idx = torch.randint(2048, (STEPS, 64), generator=g)
    net, head, _, _ = setup(seed, idx, c.general(rng, 2048))
    q, y = c.general(rng, 1024)
    before = b.forward(net, q) @ head
    data, meta = zip(*source(rng), strict=True)
    bundle, scale = prep(net, data)
    labels = [key[0] for _, key in meta]
    dim = bundle[1].shape[1]
    init = [
        0.045 * torch.randn(s, dtype=bundle[1].dtype, generator=g)
        for s in ((dim, 8), (8, 6), (dim, 6), (6,))
    ]
    batches = torch.randint(len(data), (steps, 64), generator=g)
    models = {k: learn(net, bundle, labels, batches, k, init) for k in MODES}
    assert torch.equal(before, b.forward(net, q) @ head)
    return (net, models, scale), int((before.sign() == y).sum())


def predict(system, data):
    net, models, scale = system
    bundle, _ = prep(net, data, scale)
    keys = torch.arange(len(data))
    out = {}
    for k, params in models.items():
        for sign in (1, 0, -1) if k in ("early", "middle") else (1,):
            post = weight(net, bundle, keys, k, params, sign).numpy()
            name = k + {1: "", 0: "_off", -1: "_neg"}[sign]
            out[name] = np.einsum("ni,niajk->najk", post, bundle[-1])
    return out


def evaluate(system, samples):
    data, meta = zip(*samples, strict=True)
    learned = predict(system, data)
    return [
        h.assess({**arms, **{k: z[i] for k, z in learned.items()}}, key)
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
