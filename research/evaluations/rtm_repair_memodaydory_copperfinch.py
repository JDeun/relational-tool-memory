"""Learn trust by predicting independent future reports, without maintenance labels."""

import json

import numpy as np
import rtm_repair_memodaydory_riverwarbler as r
import torch
from rtm_repair_memodaydory_riverwarbler import d, f, h, o, vec

SEEDS = range(54601001, 54601003)


def representation(old, now):
    x, parts = r.prepare(old, now)
    score = h.evidence(old, now)
    base = 0.5 * (score - score.max()) + np.log(
        np.column_stack([m.sum(1) for m, z in parts])
    )
    return x, parts, base


def repeat(old, now, parts):
    params = h.fit(old), h.fit(now)
    matrices = []
    for (_i, j), (mass, _) in zip(h.PAIRS, parts, strict=True):
        emission = o.channel(params[j][1])
        like = np.prod(np.where(o.BITS[:, None, :], emission, 1 - emission), axis=2)
        matrices.append(o.normalize(mass) @ like.T)
    return np.stack(matrices, axis=-1)


def dataset(rng, count=384):
    rows = []
    for _ in range(count):
        old, now, active, _ = r.make(rng)
        x, parts, base = representation(old, now)
        first, second = (o.calibrate(rng, active, 16) @ o.ORD).T
        target = repeat(old, now, parts)[first, second]
        rows.append((first, x[first], base[first], target))
    ids, x, base, y = map(np.concatenate, zip(*rows, strict=True))
    loc = x.mean(0)
    sd = np.maximum(x.std(0), 0.035)
    return (torch.tensor(ids), vec((x - loc) / sd), vec(base), vec(y)), (loc, sd)


def learn(net, cache, data, steps, mode, init):
    params = [a.clone().requires_grad_() for a in init]
    opt = torch.optim.Adam(params, lr=0.009)
    ids, v, base, target = data
    for idx in steps:
        opt.zero_grad(set_to_none=True)
        raw = d.forward(mode, net, cache, ids[idx], v[idx], params)
        logits = base[idx] + 2 * torch.tanh(raw)
        loss = -((torch.softmax(logits, 1) * target[idx]).sum(1)).log().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return [p.detach() for p in params]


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


def learned(bundle, scale, old, now):
    net, cache, models = bundle
    x, parts, base = representation(old, now)
    v = vec((x - scale[0]) / scale[1])
    keys = torch.arange(16)
    pred = {"baseline": r.combine(parts, vec(base).softmax(1).numpy())}
    for k, params in models.items():
        for sign in (1, 0, -1) if k in ("early", "middle") else (1,):
            logits = vec(base) + 2 * torch.tanh(
                d.forward(k, net, cache, keys, v, params, sign)
            )
            name = k + {0: "_off", 1: "", -1: "_neg"}[sign]
            pred[name] = r.combine(parts, logits.softmax(1).numpy())
    return pred


def test(rng, bundle, scale, n, i, count=4):
    rows = []
    for _ in range(count):
        old, now, active = h.data(rng, n, i)
        arms = h.models(old, now)[0]
        arms.update(learned(bundle, scale, old, now))
        true = o.tables([(1.0, *active)])
        ids = f.draw(rng, true)
        a = h.assess(arms, true, ids)
        np.testing.assert_allclose(a["baseline"], a["split_soft"], atol=1e-9)
        rows.append(a)
    return {
        k: np.mean([t[k] for t in rows], axis=0).round(10).tolist() for k in rows[0]
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    data, scale = dataset(rng)
    bundle, gen = setup(seed, rng, data)
    return {
        "seed": seed,
        "general": gen,
        "env": [[test(rng, bundle, scale, n, i) for i in range(4)] for n in (16, 48)],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
