"""Screen conditional interactions before rank smoothing with a six-feature bank."""

import json

import numpy as np
from rtm_repair_memodaydory_marigoldrail import p, r
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(201501001, 201501005)


def screening(R, obs, top=6):
    X, order, take, pos = r.data(R, obs)
    sums = np.zeros((len(order), 21))
    np.add.at(sums, pos, X[:, 1:] * take[:, None])
    prefix = np.vstack([np.zeros((1, 21)), sums.cumsum(0)])
    strength = abs(prefix[-1] - 2 * prefix).max(0)
    return np.argsort(-strength, kind="stable")[:top] + 1


def fit(R, F, obs, top=6, strength=0.8, choose=screening):
    cols = np.sort(choose(R, obs, top))
    X, order, take, pos = r.data(R, obs)
    mask = np.r_[0, cols]
    a0, b0 = np.where(~np.eye(top, dtype=bool))
    U = np.repeat(cols[a0], 2)
    V = np.repeat(cols[b0], 2)
    W = np.tile([1, -1], len(a0))
    prior = np.r_[1.0, np.full(top, 1 / top), np.full(len(U), 1 / len(U))] / 3
    gain = strength * take
    x = np.arctanh(gain)
    y = np.arctanh(0.4 * gain)
    w = np.log1p(-(gain**2)) * 0.5
    u = np.log1p(-((0.4 * gain) ** 2)) * 0.5
    terms = np.column_stack((x, (x + y) * 0.5, (x - y) * 0.5))
    entries = terms[:, :, None] * X[:, None, :]
    sums = np.zeros((len(order), 3, 22))
    np.add.at(sums, pos, entries)
    delta = np.column_stack(
        [sums[:, 0, :][:, mask], sums[:, 1, :][:, U] + sums[:, 2, :][:, V] * W]
    )
    gram = X.T @ (((w - u) * 0.5)[:, None] * X)
    offset = (
        np.log(prior)
        + np.r_[np.full(len(mask), w.sum()), (w + u).sum() * 0.5 + W * gram[U, V]]
    )
    weight = np.exp(offset - offset.max())
    post = r.belief(delta, weight / weight.sum(), 1.25 / len(order))
    signed = post[:, 0] - post[:, 1]
    old = np.eye(22)
    beta = np.vstack([old[mask], 0.7 * old[U] + (0.3 * W[:, None]) * old[V]])
    gate = np.empty((len(order), 22))
    gate[order] = strength * signed @ beta
    return np.einsum("ij,ij->i", p.design(F.reshape(-1, 6)), gate)


def prepare(seed, k, history):
    R, F, law, ask, score = p.site(seed, k)
    obs = p.collect(seed, R, ask)
    z = fit(R, F, obs)

    def audit(val):
        key, proxy = p.wiring(seed)
        j = p.stream(seed, 7).choice([v for v in range(6) if v not in (key, proxy)])
        x, y = sorted((proxy, j))
        u, v = p.i.model.PAIRS
        pair = 7 + np.flatnonzero((x == u) & (y == v))[0]
        stats = score(val)
        keep = screening(R, obs)
        return stats + [
            int(not stats[3] and col not in keep) for col in (key + 1, pair)
        ]

    return p.pack(R, F, law, history, audit, z, r.fit(R, F, obs), fit(R, F, obs, 3))


def trial(seed, k, trained, n=256):
    return p.i.study_one(seed, k, trained, n, prepare, 0.45)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
