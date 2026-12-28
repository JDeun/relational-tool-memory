"""Preserve the actually executed pair while correcting its first report."""

import json

import numpy as np
import rtm_repair_memodaydory_mistlark as e

d, c = e.d, e.c
SEEDS = range(82501001, 82501007)
WEIGHTS = np.array([[0, -0.5, 0.5], [1, 0, -1], [0, 0.5, 0.5], [1, 0, 0]])


def basis(net, ids, limit):
    r = net.rate.T[ids] * np.broadcast_to(limit, (len(ids),))[:, None]
    return np.stack((np.ones_like(r), r * net.probe.T[ids], r), 1)


def build(net, s, i, j, due):
    left = basis(net, i, 1.0)
    right = basis(net, j, due)
    products = left[:, :, None] * right[:, None]
    targets = np.column_stack((np.ones(len(net.target)), net.target))
    full = ((products * s[:, None, None]).reshape(len(i), 9, -1) @ targets).reshape(
        len(i), -1
    )
    return full[:, 1:].copy()


def one(buf, z):
    full = np.column_stack((np.ones(len(buf)), buf)).reshape(-1, 3, 3, 13)
    out = (WEIGHTS[z + 1, None, :, None] * full).sum(2).reshape(len(buf), 39)
    assert (out[:, 0] > 0).all()
    return out[:, 1:] / out[:, :1]


def read(row, y):
    t = np.column_stack((np.ones(len(row)), row)).reshape(-1, 3, 13)
    raw = (WEIGHTS[1 + y, :, None] * t).sum(1)
    assert (raw[:, 0] > 0).all()
    return raw[:, 1:] / raw[:, :1]


def plan(net, k, dev, s, changed):
    t = e.moments(s, k)
    a = e.grid(t, dev.task)
    b = e.grid(t, (dev.task + 1) % 3)
    return e.second(e.select(a, b, changed), e.first(a, b, 0.60))


def check(dev, net, k):
    q, changed = c.command(dev, 0.6)
    s = d.posterior(net, dev.history)
    policy = plan(net, k, dev, s, changed)
    i = policy.first
    y = c.observe(dev, i)
    recorded = -y
    ix = np.arange(len(q))
    j = policy.branches[ix, 1 + recorded]
    due = c.DUE[q[:, 0]]
    z = c.observe(dev, j, due)
    buf = build(net, s, i, j, due)
    small = one(buf, z)
    assert buf.shape[1] == 116 and small.shape[1] == 38
    err = 0.0
    disagree = 0
    for b in range(-1, 3):
        override = 0 * z + b
        pending = one(buf, override)
        for a in range(-1, 3):
            v = 0 * y + a
            direct = d.read(net, s, (i, v, j, override, due)) @ net.target
            pred = read(pending, v)
            err = max(err, float(abs(pred - direct).max()))
            disagree += int(((direct >= 0) != (pred >= 0)).sum())
    assert err < 1.0e-11
    _truth, side, value = c.query(dev, q)

    def snapshot(a, held):
        answer = read(held, a)
        return (
            held,
            a,
            j,
            z,
            policy.branches[ix, 1 + a],
            answer,
            c.infer(c.take(answer, q), side, value),
        )

    def same(x, t):
        return all(a.tobytes() == b.tobytes() for a, b in zip(x, t, strict=True))

    before = snapshot(recorded, small)
    after = snapshot(y, small)
    fresh = build(net, d.posterior(net, dev.history), i, j, due)
    assert buf.tobytes() == fresh.tobytes()
    assert same(snapshot(recorded, one(fresh, z)), before)
    assert same(snapshot(y, one(fresh, z)), after)
    assert np.array_equal(before[4], j) and np.array_equal(after[2], j)
    cancel = read(small, 0 * y + 2)
    missing = read(small, 0 * y)
    wrong = read(one(buf, -z), y)
    correct = after[5]
    false_cancel = np.where(y[:, None] == 0, cancel, correct)

    def count(a, b):
        return int(((a >= 0) != (b >= 0)).sum())

    metrics = c.grade(
        dev,
        q,
        {"old": before[5], "correct": correct, "drop": false_cancel, "bad": wrong},
        "correct",
    )
    return {
        "error": err,
        "disagree": disagree,
        "counts": [
            int((before[4] != after[4]).sum()),
            int((y == 0).sum()),
            count(cancel, missing),
            count(false_cancel, correct),
            count(wrong, correct),
        ],
        "scores": metrics,
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    net = d.train(rng)
    k = e.kernel(net)
    return [check(c.draw(rng, 96, i), net, k) for i in range(8)]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
