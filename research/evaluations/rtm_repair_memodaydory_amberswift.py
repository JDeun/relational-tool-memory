"""Use information-gain probes on the separate calibration circuit."""

import json

import numpy as np
import rtm_repair_memodaydory_tawnyprion as h

c, d = h.c, h.d
SEEDS = range(83101001, 83101017)


def entropy(p):
    return -p * np.log(p) - (1 - p) * np.log1p(-p)


def gain(rates, w):
    return entropy(w @ rates) - w @ entropy(rates)


def policy(rates, public, dynamic, stop, limit):
    w = np.array([0.50, 0.25, 0.25])
    count = np.zeros(12, int)
    for step in range(limit):
        if stop and w.max() >= 0.97:
            break
        idx = int(gain(rates, w).round(13).argmax()) if dynamic else step % 12
        arrival = public[count[idx], idx]
        count[idx] += 1
        r = rates[:, idx]
        w *= r if arrival else 1 - r
        w /= w.sum()
    return w, int(count.sum())


def reference(rng, mode):
    rates = c.RATES
    if mode == 3:
        rates = rates[:, :, ::-1]
    if mode == 4:
        rates = np.full_like(rates, 0.62)
    return rng.random((48, 12)) < rates.reshape(1, -1)


def assess(rng, net, mode):
    public = reference(rng, mode)
    dev = c.draw(rng, 256, mode)
    q, _ = c.command(dev, 0.6)
    i, j = d.random_ids(rng, len(q))
    s = d.posterior(net, dev.history)
    due = c.DUE[q[:, 0]]
    ledger = i, c.observe(dev, i), j, c.observe(dev, j, due), due
    maps = h.maps(net)
    raw = np.stack([h.raw(h.shift(net, v), s, ledger) for v in maps])
    out = {}
    count = {}
    for limit in (12, 48):
        for dynamic in (False, True):
            for stop in (False, True):
                name = (
                    ("info" if dynamic else "cycle")
                    + ("stop" if stop else "")
                    + str(limit)
                )
                w, n = policy(maps.reshape(3, 12), public, dynamic, stop, limit)
                out[name] = d.norm((w[:, None, None] * raw).sum(0)) @ net.target
                count[name] = n
    return {"scores": c.grade(dev, q, out, "cycle48"), "count": count}


def trial(seed):
    rng = np.random.default_rng(seed)
    net = d.train(rng)
    return [assess(rng, net, i) for i in range(8)]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
