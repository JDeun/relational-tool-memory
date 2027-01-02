"""Estimate hidden change mixtures from repeated interventions without cause labels."""

import json

import numpy as np
from rtm_repair_memodaydory_lilacpuffin import WORLD, encode

SEEDS = range(53401001, 53401033)
BITS = np.asarray(WORLD, dtype=int)
RESPONSE = np.array([encode(h) for h in WORLD], dtype=int)
ORD = np.array([8, 4, 2, 1])
PANELS = 4
OPTIONS = ("uniform", "factor", "joint", "average")


def normalize(v):
    return v / v.sum(axis=-1, keepdims=True)


def make(rng, env):
    # Configurations are in W,D,I,S order, interpreted as a binary integer.
    anchors = ((0, 1, 2, 4, 8), (0, 12, 4, 8), (0, 3, 1, 2), (7, 11, 13, 14))[env]
    mass = np.full(16, (0.065 + 0.035 * env) / 16)
    mass[list(anchors)] += rng.dirichlet(([12] + [2] * 4) if not env else [3, 8, 2, 2])
    p = normalize(mass)
    error = np.array(
        (
            (0.07, 0.12, 0.17, 0.1),
            (0.21, 0.11, 0.055, 0.16),
            (0.11, 0.19, 0.14, 0.08),
            (0.18, 0.12, 0.2, 0.09),
        )[env]
    )
    return p, error + rng.uniform(-0.022, 0.022, 4)


def calibrate(rng, truth, n):
    p, e = truth
    hidden = rng.choice(16, n, p=p)
    return RESPONSE[hidden, None, :] ^ (rng.random((n, 2, 4)) < e)


def estimate(y):
    dis = (np.count_nonzero(y[:, 0] != y[:, 1], axis=0) + 1) / (len(y) + 2)
    return np.clip((1 - np.sqrt(np.maximum(0, 1 - 2 * dis))) / 2, 0.02, 0.36)


def channel(e):
    return np.where(RESPONSE == 1, 1 - e, e)


def likelihood(y, e):
    t = channel(e)
    c = y.sum(1)
    return np.prod(t ** c[:, None, :] * (1 - t) ** (2 - c[:, None, :]), axis=2)


def em(like, factor):
    p = np.full(16, 1 / 16)
    for _ in range(16):
        h = normalize(like * p).sum(0)
        if factor:
            u = (h @ BITS + 1) / (len(like) + 2)
            p = np.prod(np.where(BITS, u, 1 - u), axis=1)
        else:
            p = normalize(h + 0.25)
    return p


def laws(y):
    e = estimate(y)
    fit = likelihood(y, e)
    out = {"uniform": [(1.0, np.full(16, 1 / 16), e)]}
    for mode in ("factor", "joint"):
        out[mode] = [(1.0, em(fit, mode == "factor"), e)]
    k = 3 * len(y) // 4
    ref = estimate(y[:k])
    scores = []
    opts = []
    for ratio in (0.67, 1, 1.5):
        u = np.clip(ratio * ref, 0.02, 0.42)
        like = likelihood(y, u)
        for independent in (True, False):
            p = em(like[:k], independent)
            scores.append(np.log(like[k:] @ p).sum())
            opts.append((p, u))
    weights = normalize(np.exp(np.asarray(scores) - max(scores)))
    out["average"] = [(w, p, u) for w, (p, u) in zip(weights, opts, strict=True)]
    return out


def tables(law):
    m = np.zeros((16, 16))
    z = np.zeros((16, 4, 2, 16))
    for w, p, e in law:
        t = channel(e)
        a = w * p * np.prod(np.where(BITS[:, None, :], t, 1 - t), axis=2)
        m += a
        z += a[:, None, None, :] * np.stack((1 - t.T, t.T), axis=1)[None, :, :, :]
    return m, z


def action(m):
    return ((m @ BITS) > 0.5 * m.sum(-1, keepdims=True) + 1e-14).astype(int), m.argmax(
        -1
    )


def assess(est, actual):
    m = est[0]
    v = actual[0]
    single, joint = action(m)
    correct = ((single[:, None, :] == BITS) * v[:, :, None]).sum((0, 1))
    brier = (v.sum(1) * ((normalize(m) - normalize(v)) ** 2).sum(1)).sum()
    return np.array([correct.mean(), v[np.arange(16), joint].sum(), brier, *correct])


def fixture(rng, env, n):
    true = make(rng, env)
    y = calibrate(rng, true, n)
    arms = {k: tables(law) for k, law in laws(y).items()}
    return arms, tables([(1.0, *true)])


def one(rng, env, n):
    arms, actual = fixture(rng, env, n)
    arms["truth"] = actual
    return {k: assess(z, actual).round(10).tolist() for k, z in arms.items()}


def trial(seed):
    rng = np.random.default_rng(seed)
    return [[one(rng, i, n) for i in range(4)] for n in (48, 192)]


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
