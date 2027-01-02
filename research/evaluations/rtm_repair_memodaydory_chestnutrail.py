"""Estimate intervention value on calibration devices, then budget each call."""

import json

import numpy as np
import rtm_repair_memodaydory_granitebaywren as e
from rtm_repair_memodaydory_granitebaywren import a, d, f, h, link, s, t

SEEDS = range(187701001, 187701005)


def gain(w, coef, q, paths):
    rows = a.h.channel(w, coef, "memory")

    def score(sign):
        return a.c.mix(paths, a.c.weights(rows, q, np.full(len(q), sign)))

    x, y = score(-1), score(1)
    total = x + y
    val = (x.max(1) + y.max(1) - total.max(1)) / total.sum(1)
    assert val.min() > -1e-12
    return np.maximum(val, 0)


def calibrate(seed, k, trained, n=512, group=None):
    dev = d.job(seed + 3000, k, n)
    st = s.start(dev, trained)
    w, u, _p, _rows, q = st
    ref = np.random.default_rng(seed + 4000).choice([-1.0, 1.0], len(u))
    out = ref * link.noise(dev, seed + 6000)
    est = link.fit(w.d, ref * out)
    R, _ = e.table(seed + 7000, k)
    valid = f.certificate(u, R) & t.active(u, dev.size)
    _, v, _ = s.finish(dev, trained, st, np.full(len(q), 3))
    S, _ = d.graph(seed + 3000, k, 0.16)
    paths = h.project(v, trained[1][2], S)
    delayed = link.compose(trained[0], np.ones_like(valid), *est[:2])
    table = []
    gains = [gain(w, c, q, paths) for c in (trained[0], delayed)]
    groups = np.zeros_like(q) if group is None else group(st)
    for i in range(1 if group is None else 4):
        mask = valid & (groups == i)
        table.append([float(v[mask].mean()) if mask.any() else 0.0 for v in gains])
    return est, table


def optimize(instant, late, rate, fail, cost):
    return np.argmax(
        np.array(
            [
                np.zeros_like(instant),
                rate * ((1 - fail) * late - cost),
                rate * instant - cost,
            ]
        ),
        axis=0,
    )


def decide(st, safe, params, rate, fail, cost):
    return np.where(safe, optimize(*np.asarray(params[0]), rate, fail, cost), 2)


def trial(seed, k, trained, n=256):
    return e.trial(seed, k, trained, n, calibrate, decide)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
