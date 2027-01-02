"""Validate correction strength before transferring across observation budgets."""

import json

import numpy as np
import rtm_repair_memodaydory_pineduskfinch as m
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(193901001, 193901005)


def train(seed, k):
    R, Y = m.trainset(seed, k)
    x = m.features(R[:, ::2]).reshape(-1, 4)
    beta = np.linalg.solve(x.T @ x + np.eye(4), x.T @ (Y - R)[:, ::2].ravel())
    valid = R[:, 1::2]
    diff = m.layer(valid, beta) - valid
    strength = np.sum(diff * (Y[:, 1::2] - valid)) / (np.square(diff).sum() + 1.0e-12)
    return beta, float(np.clip(strength, 0.0, 1.0))


def build(seed, k):
    beta, u = train(seed, k)
    R, law = m.observed(seed + 12000, k, (8, 16, 64, 128)[k // 2])
    return (
        m.layer(R, beta, u),
        law,
        {"plain": R, "force": m.layer(R, beta), "inverted": m.layer(R, beta, -1.0)},
    )


def inspect(seed, k, *args):
    beta, u = train(seed, k)
    return {"weight": [*beta.tolist(), u], "usage": [int(u == 0), int(u == 1)]}


def trial(seed, k, trained, n=256):
    return m.trial(seed, k, trained, n, diagnostic=inspect, builder=build)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
