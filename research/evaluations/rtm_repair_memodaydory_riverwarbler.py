"""Question-conditional trust in a learned population and its reader, without test labels."""

import json

import numpy as np
import rtm_repair_memodaydory_jetpuffin as h
import rtm_repair_memodaydory_meadowfinch as d
import torch
from rtm_repair_memodaydory_meadowfinch import f, o, vec

SEEDS = range(54201001, 54201003)


def make(rng):
    def sample():
        return rng.dirichlet(np.full(16, rng.uniform(0.06, 0.9))), rng.uniform(
            0.03, 0.28, 4
        )

    pair = sample(), sample()
    which = int(rng.integers(4))
    i, j = h.PAIRS[which]
    active = pair[i][0], pair[j][1]
    old = o.calibrate(rng, pair[0], 192)
    y = o.calibrate(rng, active, int(rng.choice((16, 48))))
    return old, y, active, which


def prepare(old, now):
    s = h.evidence(old, now)
    params = h.fit(old), h.fit(now)
    (p, u), (r, v) = params
    parts = [o.tables([(1.0, params[i][0], params[j][1])]) for i, j in h.PAIRS]
    obs = np.column_stack([q[0].sum(1) for q in parts])
    fixed = np.r_[
        np.log(len(now)),
        p,
        r,
        r - p,
        u,
        v,
        v - u,
        np.abs(v - u),
        np.abs(p - r).sum(),
        s - s.mean(),
        (s - s.mean()) / len(now),
    ]
    x = np.column_stack(
        (2 * o.BITS - 1, np.broadcast_to(fixed, (16, len(fixed))), np.log(obs))
    )
    return x, parts


def dataset(rng, count=384):
    rows = []
    for _ in range(count):
        old, now, active, label = make(rng)
        x, _ = prepare(old, now)
        ids = f.draw(rng, o.tables([(1.0, *active)]), 1)[0]
        rows.append((ids, x[ids], np.full(16, label)))
    ids, x, y = map(np.concatenate, zip(*rows, strict=True))
    loc = x.mean(0)
    sd = np.maximum(x.std(0), 0.035)
    return (torch.tensor(ids), vec((x - loc) / sd), torch.tensor(y)), (loc, sd)


def learn(net, cache, data, steps, mode, init):
    params = [a.clone().requires_grad_() for a in init]
    opt = torch.optim.Adam(params, lr=0.009)
    ids, v, target = data
    for idx in steps:
        opt.zero_grad(set_to_none=True)
        pred = d.forward(mode, net, cache, ids[idx], v[idx], params)
        loss = torch.nn.functional.cross_entropy(pred, target[idx])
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


def combine(parts, weights):
    # weights are conditional on the first observation. The artificial uniform
    # row mass cancels in the decision rule. Scoring always uses the true mass.
    den = np.column_stack([m.sum(1) for m, z in parts])
    factors = (weights / den / 16).T
    m = sum(w[:, None] * part[0] for w, part in zip(factors, parts, strict=True))
    z = sum(
        w[:, None, None, None] * part[1] for w, part in zip(factors, parts, strict=True)
    )
    return m, z


def learned(bundle, scale, old, now):
    net, cache, models = bundle
    x, parts = prepare(old, now)
    v = vec((x - scale[0]) / scale[1])
    keys = torch.arange(16)
    pred = {}
    for k, params in models.items():
        for sign in (1, 0, -1) if k in ("early", "middle") else (1,):
            logits = d.forward(k, net, cache, keys, v, params, sign)
            name = k + {0: "_off", 1: "", -1: "_neg"}[sign]
            pred[name] = combine(parts, logits.softmax(1).numpy())
    return pred


def test(rng, bundle, scale, n, i, count=4):
    rows = []
    for _ in range(count):
        old, now, active = h.data(rng, n, i)
        arms = h.models(old, now)[0]
        arms.update(learned(bundle, scale, old, now))
        true = o.tables([(1.0, *active)])
        rows.append(h.assess(arms, true, f.draw(rng, true)))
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
