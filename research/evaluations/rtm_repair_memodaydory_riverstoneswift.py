"""Use a rank-conditioned, two-state relationship layer before transport."""

import json

import numpy as np
import rtm_repair_memodaydory_pinebrookgull as p
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(201101001, 201101005)


def dictionary():
    eye = np.eye(22)
    motifs = np.stack(
        [
            0.7 * eye[u] + w * eye[v]
            for u in range(1, 22)
            for v in range(1, 22)
            if v != u
            for w in (0.3, -0.3)
        ]
    )
    beta = np.vstack([eye, motifs])
    return beta, np.r_[
        1.0, np.full(21, 1 / 21), np.full(len(motifs), 1 / len(motifs))
    ] / 3


def belief(delta, prior, jump):
    def move(x):
        return (1 - jump) * x + jump * x[::-1]

    alpha = np.broadcast_to(prior, (2, len(prior))) * 0.5
    emission = np.exp(np.stack([delta, -delta], axis=1))
    forward = np.empty_like(emission)
    for r, z in enumerate(emission):
        alpha = move(alpha) * z
        alpha /= alpha.sum()
        forward[r] = alpha
    beta = np.ones_like(alpha)
    for r in reversed(range(len(delta))):
        joint = beta * forward[r]
        forward[r] = joint / joint.sum()
        beta = move(beta * emission[r])
        beta /= beta.max()
    return forward


def data(R, obs):
    bits, row, y = obs
    rank, gap = p.context(R)
    freq = np.sort(R.reshape(len(rank), -1), axis=-1)
    reliability = gap / (freq[:, -1] + freq[:, -2])
    order = np.argsort(rank)
    return p.design(bits), order, y * reliability[row], np.argsort(order)[row]


def evidence(R, obs, strength=0.8):
    beta, prior = dictionary()
    X, order, take, pos = data(R, obs)
    raw = (X @ beta.T) * (take * strength)[:, None]
    logplus = np.log1p(raw)
    logminus = np.log1p(-raw)
    delta = np.zeros((len(order), len(prior)))
    np.add.at(delta, pos, (logplus - logminus) * 0.5)
    offset = 0.5 * (logplus + logminus).sum(0) + np.log(prior)
    weight = np.exp(offset - offset.max())
    return delta, weight / weight.sum(), beta, order


def fit(R, F, obs, strength=0.8):
    delta, prior, beta, order = evidence(R, obs, strength)
    joint = belief(delta, prior, 1.25 / len(order))
    weights = np.empty((len(order), 22))
    weights[order] = strength * (joint[:, 0] - joint[:, 1]) @ beta
    return np.einsum("ij,ij->i", p.design(F.reshape(-1, 6)), weights)


def prepare(seed, k, history):
    R, F, law, ask, score = p.site(seed, k)
    obs = p.collect(seed, R, ask)
    return p.pack(
        R, F, law, history, score, fit(R, F, obs), p.fit(R, F, obs, 1), p.fit(R, F, obs)
    )


def trial(seed, k, trained, n=256):
    return p.i.study_one(seed, k, trained, n, prepare, 0.45)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
