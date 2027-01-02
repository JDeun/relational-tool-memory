"""Integrate a shared unknown flat delivery rate and compress the answer calculation."""

import json
from math import comb

import numpy as np
import rtm_repair_memodaydory_frostwarbler as f
import rtm_repair_memodaydory_saltprion as v

p, d, c = f.p, f.d, f.c
SEEDS = range(89701001, 89701007)
x, weights = np.polynomial.legendre.leggauss(26)
LEVEL = (1 + x) / 2
PRIOR = np.r_[0.50, 0.25, weights / 8]


def basis(x):
    a = np.zeros((len(x) + 2, 5))
    a[:2, :2] = np.eye(2)
    a[2:, 2:] = np.column_stack((1 - 3 * x + 2 * x**2, 4 * x - 4 * x**2, 2 * x**2 - x))
    return a


def rates(net, x=LEVEL):
    b = p.h.maps(net)[:2]
    return np.concatenate([b, x[:, None, None, None] * np.ones_like(b[0])])


def models(net, x=LEVEL):
    return [p.h.shift(net, r) for r in rates(net, x)]


def anchors(net):
    return models(net, np.array([0.0, 0.5, 1.0]))


def design(rng, net):
    dev, _ = f.draw(rng, 32, np.zeros(4))
    r = f.log(dev)
    return d.posterior(net, r.hist), dev.task, r.i, r.j, r.due


def table(models, panel):
    return v.make(models, panel)[0] * (0.92 / v.GOOD)


def verify():
    worst = 0.0
    for n in range(49):
        for k in range(n + 1):
            m = PRIOR[2:] * 4 * LEVEL**k * (1 - LEVEL) ** (n - k)
            exact = 1 / ((n + 1) * comb(n, k))
            u = (k + 1) / (n + 2)
            v = u * (k + 2) / (n + 3)
            for t in f.DUE:
                direct = (
                    np.array(
                        [
                            m @ a
                            for a in (
                                (1 - LEVEL) * (1 - t * LEVEL),
                                (1 - LEVEL) * t * LEVEL,
                                LEVEL * (1 - t * LEVEL),
                                t * LEVEL**2,
                            )
                        ]
                    )
                    / exact
                )
                pair = np.array(
                    [1 - (1 + t) * u + t * v, t * (u - v), u - t * v, t * v]
                )
                worst = max(worst, abs(direct - pair).max(), abs(m.sum() / exact - 1))
    assert worst < 1e-11
    return float(worst)


def trial(seed):
    rng = np.random.default_rng(seed)
    net, _ = f.train(rng)
    panel = design(rng, net)
    allrows = table(models(net), panel)
    compressed = table(anchors(net), panel)
    P = basis(LEVEL)
    err = abs(allrows - P @ compressed).max()
    tests = 0
    for n in range(0, 49, 2):
        for successes in range(n + 1):
            w = PRIOR.copy()
            w[2:] *= LEVEL**successes * (1 - LEVEL) ** (n - successes)
            w[2:] *= 0.25 / w[2:].sum()
            err = max(err, abs(w @ allrows - (w @ P) @ compressed).max())
            tests += 1
    assert err < 1e-11
    return [tests, float(err)]


def study(seeds=SEEDS):
    return {"error": verify(), "cases": [trial(s) for s in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
