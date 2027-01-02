"""Use complete input crosses on informative rows in each inferred group."""

import json

import numpy as np
import rtm_repair_memodaydory_dewbrookwren as u
import rtm_repair_memodaydory_rainstonechat as net
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(203901001, 203901005)


def plan(seed, R, M, prior):
    grid = (np.arange(64)[:, None] & (2 ** np.arange(6))) != 0
    X = np.empty((384, 6), bool)
    row = np.empty(384, int)
    rng = u.stream(seed, 15)
    choose = u.stream(seed, 16)
    gap = u.p.context(R)[1]
    for j in range(2):
        X[j::2] = np.vstack([rng.permutation(grid) for _ in range(3)])
        ids = np.flatnonzero(M[:, prior] == j)
        if not len(ids):
            ids = np.arange(len(M))
        pool = ids[np.argsort(-gap[ids], kind="stable")[: max(1, len(ids) // 3)]]
        row[j::2] = choose.choice(pool, size=192)
    return X, row


def prepare(seed, k, history):
    prior, _ = u.past(seed, k)
    R, F, M, law, ask, audit = u.circuit(seed, k)
    X, row = plan(seed, R, M, prior)
    obs = (X, row, ask(X, row))
    naive = u.collect(seed, R, u.circuit(seed, k)[4])
    random = naive[0], row, u.circuit(seed, k)[4](naive[0], row)

    def fit(obs, idx=prior):
        gate, prob = net.fit(R, M, obs, idx)
        return net.apply(F, gate), prob

    z, w = fit(obs)
    fresh = u.discover(R, M, obs)
    ctrl = [fit(naive)[0], fit(random)[0], fit(obs, None)[0]]
    pack, info, check = u.bundle(
        R, F, law, history, z, ctrl, lambda: audit(z, prior, int(w.argmax()), fresh)
    )
    info["selection"] = [int(np.unique(t[1]).size) for t in (obs, naive, random)] + [
        int((t[2] == 0).sum()) for t in (obs, naive, random)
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
