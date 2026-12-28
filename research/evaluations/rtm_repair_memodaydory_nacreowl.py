"""Choose two distinct sites either together or using the actual first result."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_smaltkite as d

c, m, h = d.c, d.m, d.h
SEEDS = range(79701001, 79701007)
Y = (-1, 0, 1)
P = np.array([0.45, 0.10, 0.45])
VALID = np.arange(8)[:, None] // 2 != np.arange(8)[None, :] // 2
I, J = np.where(VALID)


class Plan(NamedTuple):
    first: np.ndarray
    branches: np.ndarray


def factorize(s):
    q = s.reshape(len(s), -1, 16)
    mass = q.sum(2, keepdims=True)
    u = (q @ d.a.SIGN) / np.maximum(mass, 1.0e-90)
    z = mass.copy()
    for i in range(4):
        z = z * (1 + u[:, :, i, None] * d.a.SIGN[:, i]) / 2
    return z.reshape(s.shape)


def matrix(net):
    probes = np.column_stack((np.ones(len(net.prior)), net.probe))
    target = np.column_stack((net.target, d.TYPE))
    pairs = probes[:, :, None] * probes[:, None, :]
    return (pairs[:, :, :, None] * target[:, None, None, :]).reshape(len(target), -1)


def moments(s, mat):
    return (s @ mat).reshape(len(s), 9, 9, 22)


def grid(t, goal="pair", rate=0.90, weights=None):
    target = t[..., :12] if goal == "pair" else t[..., 12:]
    out = []
    for y in Y:
        row = target[:, 0:1] + y * target[:, 1:]
        z = row[:, :, 0:1]
        v = row[:, :, 1:]
        if goal == "pair":
            raw = (1 - rate) * abs(z) + rate * np.maximum(abs(z), abs(v))
            score = raw.mean(-1) if weights is None else (raw * weights).sum(-1)
        else:
            assert goal == "cause"
            score = (1 - rate) * z.max(-1) + rate * (
                (z + v).max(-1) + (z - v).max(-1)
            ) / 2
        out.append(np.where(VALID, score, -10.0))
    return np.stack(out, 1)


def arg(v):
    return v.round(12).argmax(-1)


def choose(g, adaptive):
    n = len(g)
    if adaptive:
        first = arg((g.max(3) * P[None, :, None]).sum(1))
        second = arg(g[np.arange(n), :, first, :])
    else:
        flat = arg((g * P[None, :, None, None]).sum(1).reshape(n, 64))
        first = flat // 8
        second = np.repeat((flat % 8)[:, None], 3, 1)
    assert (first[:, None] // 2 != second // 2).all()
    return Plan(first, second)


def value(g, plan):
    i, j = plan
    vals = g[np.arange(len(i))[:, None], np.arange(3), i[:, None], j]
    return vals @ P


def expanded(net, s, rate):
    pair = []
    cause = []
    for y in Y:
        row = []
        label = []
        for z, scale in zip(Y, (rate / 2, 1 - rate, rate / 2), strict=True):
            coeff = (1 + y * net.probe[:, I]) * (1 + z * net.probe[:, J])
            mass = s[:, None, :] * coeff.T
            row.append(abs(mass @ net.target).mean(-1) * scale)
            label.append((mass @ d.TYPE).max(-1) * scale)
        pair.append(sum(row))
        cause.append(sum(label))
    return np.stack(pair, 1), np.stack(cause, 1)


def trial(seed):
    rng = np.random.default_rng(seed)
    net = d.train(rng)
    x = np.concatenate([c.prefix(c.draw(rng, 1, i)) for i in range(c.NENV)])
    s = d.posterior(x, net)
    mat = matrix(net)
    err = []
    for cond in (s, factorize(s)):
        t = moments(cond, mat)
        for rate in (0.9, 0.65):
            for goal, truth in zip(
                ("pair", "cause"), expanded(net, cond, rate), strict=True
            ):
                g = grid(t, goal, rate)
                np.testing.assert_allclose(g[:, :, I, J], truth, rtol=0, atol=1.0e-11)
                adaptive = value(g, choose(g, True))
                fixed = value(g, choose(g, False))
                assert (adaptive + 2.0e-12 >= fixed).all()
                err.append(
                    [
                        float(abs(g[:, :, I, J] - truth).max()),
                        float((adaptive - fixed).mean()),
                    ]
                )
    return err


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), allow_nan=False, sort_keys=True))
