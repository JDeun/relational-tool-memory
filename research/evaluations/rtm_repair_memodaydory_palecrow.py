"""Calibrate probabilities on a reference circuit. Only measured history enters deployment."""

import json
from itertools import product
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_frostpetrel as c

SEEDS = range(81701001, 81701009)
B, K, U = np.array(list(product(range(2), range(3), range(16)))).T
S = 2 * ((U[:, None] >> np.arange(4)) & 1) - 1
ACT = np.arange(8)
MATCH = K[:, None] == ACT % 2
CAUSE = np.eye(3)[K]


class Model(NamedTuple):
    prior: np.ndarray
    rate: np.ndarray
    probe: np.ndarray
    target: np.ndarray
    old: np.ndarray
    params: np.ndarray


def model(rate, r, m, p, b):
    sign = np.mean(
        [np.prod(np.where(S == j, 1 - p, p), axis=1) for j in (-1, 1)], axis=0
    )
    prior = sign * np.where(B == 1, b, 1 - b) / 3
    old = S[:, ACT // 2] * MATCH * m
    target = (
        S[:, :, None]
        * np.column_stack((np.ones(len(B)), 2 * CAUSE[:, :2] - 1))[:, None, :]
        * r
    )
    return Model(
        prior,
        rate[B[:, None], K[:, None], ACT % 2],
        old * (1 - 2 * B)[:, None],
        target.reshape(len(B), 12),
        old,
        np.array([r, m, p, b]),
    )


def train(rng):
    rate = (1 + (rng.random((96, 2, 3, 2)) < c.RATES).sum(0)) / 98

    def freq(p):
        return (1 + int((rng.random(1152) < p).sum())) / 1154

    return model(rate, 1 - 2 * freq(0.24), 1 - 2 * freq(0.18), freq(0.19), freq(0.22))


def norm(s):
    return s / s.sum(1, keepdims=True)


def posterior(net, hist):
    obs, op, old = hist
    mass = np.broadcast_to(net.prior, (len(obs), len(B))).copy()
    for i in range(4):
        mass *= 1 + obs[:, i, None] * S[:, i] * net.params[0]
        mass *= 1 + old[:, i, None] * net.old.T[2 * i + op[:, i]]
    return norm(mass)


def likelihood(net, i, y, due, mode="all"):
    y = y[:, None]
    r = net.rate.T[i] * np.broadcast_to(due, (len(y),))[:, None]
    mean = net.probe.T[i]
    hit = (1 + y * mean) / 2
    if mode == "sign":
        v = np.where(y == 0, 1.0, hit)
    elif mode == "arrival":
        v = np.where(y == 0, 1 - r, r)
    else:
        v = np.where(y == 0, 1 - r, r * hit)
    if mode == "independent":
        b = net.params[-1]
        v = np.tile((1 - b) * v[:, :48] + b * v[:, 48:], (1, 2))
    return np.where(y == c.CANCEL, 1.0, v)


def read(net, s, ledger, mode="all"):
    i, y, j, z, due = ledger
    a = likelihood(net, i, y, 1.0, mode)
    b = likelihood(net, j, z, due, mode)
    return norm(s * a * b)


def random_ids(rng, n):
    i = rng.integers(8, size=n)
    j = 2 * ((i // 2 + rng.integers(1, 4, size=n)) % 4) + rng.integers(2, size=n)
    return i, j


def assess(dev, net, rng):
    s = posterior(net, dev.history)
    q, _ = c.command(dev, 0.6)
    i, j = random_ids(rng, len(q))
    due = c.DUE[q[:, 0]]
    y = c.observe(dev, i)
    z = c.observe(dev, j, due)
    ledger = i, y, j, z, due
    scores = {
        k: read(net, s, ledger, k) @ net.target
        for k in ("all", "sign", "arrival", "independent")
    }
    scores["prior"] = s @ net.target
    both = (y == 0) & (z == 0)
    a, b = [c.take(scores[k], q)[both] for k in ("all", "sign")]
    assert np.allclose(b, c.take(scores["prior"], q)[both], atol=1e-12, rtol=0)
    return {
        "scores": c.grade(dev, q, scores, "sign"),
        "counts": [
            int(v.sum()) for v in (abs(y), abs(z), both, ((a >= 0) != (b >= 0)))
        ],
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    net = train(rng)
    return {
        "params": net.params.tolist(),
        "env": [assess(c.draw(rng, 256, k), net, rng) for k in range(len(c.MODES))],
    }


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
