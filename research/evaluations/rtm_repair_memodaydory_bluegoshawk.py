"""Condition observation writes on prior reliability estimated from previous devices."""

import json

import numpy as np
import rtm_repair_memodaydory_junewren as j
import rtm_repair_memodaydory_velvetgull as v
import torch

g = v.g
d = g.d
SEEDS = range(60801001, 60801003)


def context(data, z, ix, obs, rates):
    tags = np.stack([t for _, t in data])

    def both(r):
        return np.stack([g.prior(r[tags ^ i]) for i in (0, 1)], 1)

    base = both(g.RISK)
    joint = base[:, :, :, None] * z[:, None]
    after = (joint * j.check(ix, obs)[:, None]).sum((2, 3))
    a = j.forecast(after, j.RATE)

    def blend(q):
        return d.norm(
            ((1 - a[:, None]) * q[:, 0] + a[:, None] * q[:, 1])[:, :, None] * z
        )

    return a, {"full": blend(base), "history": blend(both(rates))}


def apply(pack, a):
    c, u, s, z = pack

    def alter(x, r):
        y = x.clone()
        y[..., :4] = (1 - r) * x[..., :4] + r * x[..., [1, 0, 3, 2]]
        return y

    return c, alter(u, a[:, None, None]), alter(s, a[:, None]), z


def predict(net, models, pack, a):
    idx = torch.arange(len(a))
    soft = apply(pack, a)
    reverse = apply(pack, torch.ones_like(a))
    z = pack[-1]
    out = {}
    for k, params in models.items():
        ab = v.ABLATE if k in ("early", "middle") else {"": (1, 1)}
        for suffix, scale in ab.items():
            out[k + suffix] = v.predict(net, soft, idx, k, params, scale).numpy()
        prior = v.state(net, pack, idx, k, params)[1]
        other = v.state(net, reverse, idx, k, params)[1]
        w = (1 - a[:, None]) * prior + a[:, None] * other
        out[k + "_late"] = d.norm((z * w[:, :, None]).numpy())
        out[k + "_fixed"] = d.norm((z * prior[:, :, None]).numpy())
    return out


def evaluate(system, rng, e):
    net, models, rates = system
    data, meta = zip(
        *(g.generate(rng, (6, 0.5, 0.6, 0.5, s)) for s in j.hidden(rng, e, 96)),
        strict=True,
    )
    pack = v.prepare(net, data)
    z = pack[-1].numpy()
    out = g.fixed(data, z, rates)
    ix = d.next_index(out["flat"], "find", np.zeros((len(data), 8), bool))
    obs = np.array([key[0] for key in meta]) == ix
    a, arms = context(data, z, ix, obs, rates)
    out.update(arms)
    out.update(predict(net, models, pack, v.vec(a)))
    scores = {}
    label = np.array([key[1] for key in meta])
    for name, p in out.items():
        old = d.decide(p.sum(1))
        post = d.update(p, ix, obs)
        scores[name] = np.r_[
            d.grade(p, old, label).sum(0)[:2], d.grade(post, old, label).sum(0)
        ].tolist()
    return scores


def trial(seed):
    rng = np.random.default_rng(seed)
    system, gen = v.fit(seed, rng, True)
    return {
        "seed": seed,
        "general": gen,
        "env": [evaluate(system, rng, e) for e in range(4)],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(i) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
