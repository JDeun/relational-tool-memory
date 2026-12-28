"""Conditional trust with signed, independently measured targets instead of labels."""

import json

import numpy as np
import rtm_repair_memodaydory_copperfinch as p
import torch
from rtm_repair_memodaydory_copperfinch import d, o, r, vec

SEEDS = range(55001001, 55001003)


def signed(read, e):
    avg = read.mean(1)
    match = np.where(o.RESPONSE[None, :, :], avg[:, None, :], 1 - avg[:, None, :])
    return ((match - e) / (1 - 2 * e)).prod(2)


def draw(rng, truth):
    law, e = truth
    # Only the simulated device sees h. The learner receives first and audit readings.
    h = rng.choice(16, 16, p=law)
    raw = o.RESPONSE[h, None, :] ^ (rng.random((16, 4, 4)) < e)
    pilot = (rng.random((128, 4)) < e).mean(0)
    return raw[:, 0] @ o.ORD, signed(raw[:, 1:], np.clip(pilot, 0.02, 0.38))


def dataset(rng, count=384):
    rows = []
    for _ in range(count):
        old, now, active, _ = r.make(rng)
        x, parts, base = p.representation(old, now)
        first, y = draw(rng, active)
        post = np.stack([o.normalize(m) for m, _ in parts], axis=1)
        rows.append((first, x[first], base[first], post[first], y))
    ids, x, base, laws, target = map(np.concatenate, zip(*rows, strict=True))
    loc = x.mean(0)
    sd = np.maximum(x.std(0), 0.035)
    return (
        torch.tensor(ids),
        vec((x - loc) / sd),
        vec(base),
        vec(laws),
        vec(target),
    ), (loc, sd)


def learn(net, cache, data, steps, mode, init):
    params = [a.clone().requires_grad_() for a in init]
    opt = torch.optim.Adam(params, lr=0.009)
    ids, v, base, laws, target = data
    mask = vec(o.BITS)
    for idx in steps:
        opt.zero_grad(set_to_none=True)
        raw = d.forward(mode, net, cache, ids[idx], v[idx], params)
        logits = base[idx] + 2 * torch.tanh(raw)
        post = (torch.softmax(logits, 1)[:, :, None] * laws[idx]).sum(1)
        bits = post @ mask
        loss = (post * (post - 2 * target[idx])).sum(1).mean() + (
            bits * (bits - 2 * target[idx] @ mask)
        ).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return [z.detach() for z in params]


def setup(seed, rng, data, steps=128):
    g = torch.Generator().manual_seed(seed + 6000)
    ids = torch.randint(2048, (d.STEPS, 64), generator=g)
    net, head, _, _ = d.setup(seed, ids, d.c.general(rng, 2048))
    q, y = d.c.general(rng, 1024)
    before = d.b.forward(net, q) @ head
    cache = d.context(net)
    size = data[1].shape[1]
    init = [
        0.04 * torch.randn(s, dtype=cache[0].dtype, generator=g)
        for s in ((size, 8), (8, 4), (size, 4), (4,))
    ]
    idx = torch.randint(len(data[0]), (steps, 64), generator=g)
    models = {k: learn(net, cache, data, idx, k, init) for k in d.MODES}
    assert torch.equal(before, d.b.forward(net, q) @ head)
    return (net, cache, models), int((before.sign() == y).sum())


def trial(seed):
    rng = np.random.default_rng(seed)
    data, scale = dataset(rng)
    bundle, gen = setup(seed, rng, data)
    return {
        "seed": seed,
        "general": gen,
        "env": [[p.test(rng, bundle, scale, n, i) for i in range(4)] for n in (16, 48)],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
