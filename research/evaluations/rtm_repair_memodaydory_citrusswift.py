"""When a bounded write can be skipped even for marginal answers."""

import json

import numpy as np
import rtm_repair_memodaydory_hollyswift as h

SEEDS = range(66601001, 66601009)


def safe(p):
    s = p @ h.c.BITS
    a = np.minimum(s, 1 - s)
    b = np.sort(p, 1)
    return np.column_stack((1 - a > 1.5 * a + 1.0e-9, b[:, 3] > 1.5 * b[:, 2] + 1.0e-9))


def coverage(p, truth):
    sure = safe(p)
    hit = h.c.decide(p) == truth
    return np.r_[
        sure.sum(0),
        int(sure.all(1).sum()),
        (~sure & ~hit).sum(0),
        (~sure & hit).sum(0),
        hit.sum(0),
    ].tolist()


def evaluate(system, rng, e):
    o, z = h.g.panel(rng, e, 128)
    v = h.links(o, system[2])["blend"]
    _, j = h.read(system, o, "corrected")
    pre = h.blend(v, j.sum(2).mean(1))
    _, _, w = h.c.act(o, z, j)
    post = h.blend(v, w)
    a = h.g.target(o, z)
    truth = np.column_stack((a, a @ np.array([2, 1])))
    return [coverage(p, truth) for p in (pre, post)]


def trial(seed):
    rng = np.random.default_rng(seed)
    m = h.fit(rng)
    return [evaluate(m, rng, e) for e in range(4)]


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
