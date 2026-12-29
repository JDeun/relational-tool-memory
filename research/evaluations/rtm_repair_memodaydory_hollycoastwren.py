"""Combine local paired calibration with condition-specific opportunity cost."""

import json

import numpy as np
import rtm_repair_memodaydory_whitegrovelark as local
from rtm_repair_memodaydory_chestnutrail import a, d, e, f, gain, h, link, s, t
from rtm_repair_memodaydory_jadehollowjay import decide, group

SEEDS = range(188901001, 188901005)


def calibrate(seed, k, trained, n=512, group=group):
    dev = d.job(seed + 3000, k, n)
    st = s.start(dev, trained)
    w, u, _p, _rows, q = st
    ref = np.random.default_rng(seed + 4000).choice([-1.0, 1.0], n)
    out = ref * link.noise(dev, seed + 6000)[:n]
    z = local.proxy(dev, seed + 7000, n)
    est = local.recover(ref * out, z, trained[0][:, 0])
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


def plan(k):
    return (0.25, 0.75)[k % 2], (0.0, 0.10)[k // 4], (0.001, 0.010)[k // 2 % 2]


def trial(seed, k, trained, n=256):
    return e.trial(seed, k, trained, n, calibrate, decide, plan)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
