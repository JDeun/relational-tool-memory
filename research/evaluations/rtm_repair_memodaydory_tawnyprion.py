"""Calibrate trust using a small independent set of controlled reference circuits."""

import json

import numpy as np
import rtm_repair_memodaydory_palecrow as d

c = d.c
SEEDS = range(82301001, 82301013)


def maps(net):
    v = net.rate.reshape(2, 3, 16, 8)[:, :, 0, :2]
    return np.stack([v, v[:, :, ::-1], np.full_like(v, v.mean())])


def update(rates, seen):
    n = len(seen)
    arrived = seen.sum(0)
    logp = np.log([0.5, 0.25, 0.25]) + (
        arrived * np.log(rates) + (n - arrived) * np.log1p(-rates)
    ).sum((1, 2, 3))
    weights = np.exp(logp - logp.max())
    return weights / weights.sum(), (arrived + 1) / (n + 2)


def controls(rng, i):
    rate = c.RATES
    if i == 3:
        rate = rate[:, :, ::-1]
    if i == 4:
        rate = np.full_like(rate, 0.62)
    return rng.random((8, 2, 3, 2)) < rate


def shift(net, v):
    return net._replace(rate=v[d.B[:, None], d.K[:, None], d.ACT % 2])


def raw(net, s, ledger):
    i, y, j, z, due = ledger
    return s * d.likelihood(net, i, y, 1.0) * d.likelihood(net, j, z, due)


def scores(net, s, ledger, seen):
    rates = maps(net)
    mass = np.stack([raw(shift(net, v), s, ledger) for v in rates])
    ans = {
        "fixed": d.norm(mass[0]) @ net.target,
        "ignore": d.read(net, s, ledger, "sign") @ net.target,
    }
    details = {}
    for n in (0, 1, 8):
        w, v = update(rates, seen[:n])
        details[n] = w.round(8).tolist()
        ans["mix" + str(n)] = d.norm((w[:, None, None] * mass).sum(0)) @ net.target
        if n:
            ans["pick" + str(n)] = d.norm(mass[w.argmax()]) @ net.target
            ans["local" + str(n)] = d.norm(raw(shift(net, v), s, ledger)) @ net.target
    return ans, details


def assess(rng, mode, net):
    seen = controls(rng, mode)
    dev = c.draw(rng, 256, mode)
    s = d.posterior(net, dev.history)
    q, _ = c.command(dev, 0.6)
    i, j = d.random_ids(rng, len(q))
    due = c.DUE[q[:, 0]]
    ledger = i, c.observe(dev, i), j, c.observe(dev, j, due), due
    out, w = scores(net, s, ledger, seen)
    return {"scores": c.grade(dev, q, out, "fixed"), "weight": w}


def trial(seed):
    rng = np.random.default_rng(seed)
    net = d.train(rng)
    return [assess(rng, i, net) for i in range(len(c.MODES))]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
