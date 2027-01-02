"""Choose rows with informative outputs while balancing a learned group."""

import json

import numpy as np
import rtm_repair_memodaydory_dewbrookwren as u
import rtm_repair_memodaydory_rainstonechat as net
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(203501001, 203501005)


def plan(seed, R, attr, prior):
    X = u.stream(seed, 10).choice([False, True], size=(384, 6))
    # Use the exact random input prefix for every control.
    gap = u.p.context(R)[1]
    res = u.stream(seed, 12)
    n = len(attr)
    random = res.integers(n, size=384)
    best = np.argsort(-gap, kind="stable")[: max(n // 3, 1)]
    concentrated = u.stream(seed, 13).choice(best, size=192)
    paired = np.empty(192, dtype=int)
    rng = u.stream(seed, 14)
    for j in range(2):
        idx = np.flatnonzero(attr[:, prior] == j)
        if not len(idx):
            idx = np.arange(n)
        high = idx[np.argsort(-gap[idx], kind="stable")[: max(len(idx) // 3, 1)]]
        paired[j::2] = rng.choice(high, size=96)
    return X, paired, random, concentrated


def prepare(seed, k, history):
    prior, _ = u.past(seed, k)
    R, F, M, law, ask, audit = u.circuit(seed, k)
    X, row, rand, peak = plan(seed, R, M, prior)
    obs = (X[:192], row, ask(X[:192], row))
    uniform = (X, rand, u.circuit(seed, k)[4](X, rand))
    top = (X[:192], peak, u.circuit(seed, k)[4](X[:192], peak))
    gate, w = net.fit(R, M, obs, prior)
    z = net.apply(F, gate)
    fresh = u.discover(R, M, obs)

    def predict(rec):
        return net.apply(F, net.fit(R, M, rec, prior)[0])

    ctrl = [predict(rec) for rec in (uniform, u.subset(uniform, 0, 192), top)]
    pack, info, check = u.bundle(
        R,
        F,
        law,
        history,
        z,
        ctrl,
        lambda: audit(z, prior, int(w.argmax()), fresh),
        192,
    )
    info["selection"] = [int(np.unique(t).size) for t in (row, rand[:192], peak)] + [
        int((r[2] == 0).sum()) for r in (obs, u.subset(uniform, 0, 192), top)
    ]
    return pack, info, check


def trial(seed, k, trained, n=256):
    return u.p.i.study_one(seed, k, trained, n, prepare, 0.45)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
