"""Learn a local timing regime from unlabeled, already executed random probes."""

import json

import numpy as np
import rtm_repair_memodaydory_tawnyprion as h

c, d = h.c, h.d
SEEDS = range(83301001, 83301013)


def logbook(dev, rng):
    q, _ = c.command(dev, 0.6)
    i, j = d.random_ids(rng, len(q))
    due = c.DUE[q[:, 0]]
    return q, (i, c.observe(dev, i), j, c.observe(dev, j, due), due)


def evidence(net, s, ledger, mode):
    i, y, j, z, due = ledger
    l = d.likelihood(net, i, y, 1.0, mode)
    r = d.likelihood(net, j, z, due, mode)
    return (s * l * r).sum(1)


def weights(models, hist, ledger):
    s = d.posterior(models[0], hist)
    out = {}
    for key, mass, mode in (
        ("all", s, "all"),
        ("time", s, "arrival"),
        ("bare", models[0].prior, "arrival"),
    ):
        p = np.stack([evidence(net, mass, ledger, mode) for net in models])
        for n in (6, 48):
            log = np.log([0.5, 0.25, 0.25]) + np.log(p[:, :n]).sum(1)
            w = np.exp(log - log.max())
            out[key + str(n)] = w / w.sum()
    return out


def assess(rng, mode, net):
    past = c.draw(rng, 48, mode)
    _, ledger = logbook(past, rng)
    rates = h.maps(net)
    models = [h.shift(net, r) for r in rates]
    w = weights(models, past.history, ledger)
    seen = h.controls(rng, mode)
    for n in (1, 8):
        w["anchor" + str(6 * n)] = h.update(rates, seen[:n])[0]
    w.update(fixed=np.array([1.0, 0.0, 0.0]), mix=np.array([0.50, 0.25, 0.25]))
    dev = c.draw(rng, 256, mode)
    q, now = logbook(dev, rng)
    s = d.posterior(net, dev.history)
    raw = np.stack([h.raw(m, s, now) for m in models])
    out = {
        k: d.norm((v[:, None, None] * raw).sum(0)) @ net.target for k, v in w.items()
    }
    return {
        "scores": c.grade(dev, q, out, "fixed"),
        "weights": {k: v.round(9).tolist() for k, v in w.items()},
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    net = d.train(rng)
    return [assess(rng, i, net) for i in range(8)]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
