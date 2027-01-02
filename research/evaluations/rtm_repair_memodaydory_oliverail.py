"""Estimate a symmetric wiring prior from other unlabeled device groups."""

import json

import numpy as np
import rtm_repair_memodaydory_shadowchat as s

h, e, f, a = s.h, s.e, s.f, s.a
SEEDS = range(89501001, 89501017)


def orbit():
    count = np.sort(np.stack([(f.R == v).sum(1) for v in (-1, 1)], 1), 1)
    equal = (count[:, None] == count[None, :]).all(2)
    return equal / equal.sum(1, keepdims=True)


def estimate(x):
    pool = orbit()
    ll = np.log(x).reshape(96, 24, 81).sum(1)
    like = np.exp(ll - ll.max(1, keepdims=True))
    w = a.PRIOR
    for _ in range(8):
        mass = h.d.norm(like * w).sum(0)
        w = h.unit(mass @ pool + 4 * a.PRIOR)
    return w


def train(rng, m, k):
    z = np.array([f.links(rng)[rng.integers(6)] for _ in range(96)])
    v, g = e.draw(rng, 2304, np.repeat(z, 24, axis=0))
    r = e.log(rng, v)
    return [estimate(e.likelihood(m, k, r, g, mode)) for mode in ("all", "arrival")]


def assess(rng, m, rho, k, prior, u, v):
    r, g, cut = e.ledger(rng, u, v)
    rows = e.likelihood(m, k, r, g)
    w = {
        key: h.change(rows, initial=old)
        for key, old in zip(
            ("learn", "time", "uniform", "shared", "same"),
            (*prior, h.START, a.PRIOR, a.SAME),
            strict=True,
        )
    }
    w.update(ignore=h.E[40], oracle=h.one(v))
    dev, x = e.draw(rng, 192, v)
    t = e.posterior(m, e.log(rng, dev))[1]
    target = m.target[e.FLIP]
    scores = {key: s.joint(t, target, x, s.table(k, z)) for key, z in w.items()}
    scores["marginal"] = s.product(t, target, x * rho * (w["learn"] @ f.R))
    return {
        "scores": h.grade(dev, scores, "ignore"),
        "cut": cut,
        "prior": [float(q[[0, 40, 80]].sum()) for q in prior],
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    m, rho = e.train(rng)
    k = f.kernel(rho)
    prior = train(rng, m, k)
    links = f.links(rng)
    return [assess(rng, m, rho, k, prior, links[i], links[j]) for i, j in h.PATHS]


def study(seeds=SEEDS):
    return h.report([trial(s) for s in seeds], seeds, "learn")


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
