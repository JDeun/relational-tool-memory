"""Discriminate competing transferred channels from local paired interventions."""

import json

import numpy as np
import rtm_repair_memodaydory_firharborlark as base
from rtm_repair_memodaydory_firharborlark import a, d

SEEDS = range(189701001, 189701005)


def regime(seed):
    return np.random.default_rng(seed + 1000).choice([-1.0, 1.0])


def portfolio(seed, k, nlocal=48):
    n = 768
    dev = d.job(seed + 3000, k, n // 2)
    hist = dev.observe().d
    rng = np.random.default_rng(seed + 4000)
    loc = rng.integers(3, size=n)
    send = rng.choice([-1.0, 1.0], (2, n))
    nold = (n - nlocal) // 2
    groups = np.repeat([0, 1, 2], [nold, nold, nlocal])
    laws = [base.channel(dev._coef, 0.52 * j, 0.65 * j) for j in (1, -1, regime(seed))]
    mus = np.stack(laws)[groups, :, loc]
    z = mus[:, 0] + mus[:, 1] * dev._cause
    alpha, beta = dev._coef[:, 0]

    def port(offset, code, mu):
        ans = code * np.where(
            np.random.default_rng(seed + offset).random(n) < (1 + mu) / 2, 1.0, -1.0
        )
        return ans * code

    w = port(6000, send[0], z)
    v = port(7000, send[1], alpha + beta * dev._cause)
    return [tuple(x[groups == j] for x in (hist, loc, w, v)) for j in range(3)]


def estimate(panel, trained):
    hist, loc, x, v = panel
    return base.estimate(
        (hist, loc, x, lambda n: (v, np.ones_like(v, dtype=bool))), trained, len(v)
    )


def likelihood(panel, coef, proxy):
    d, loc, w, v = panel
    x, y = coef[:, loc]
    a, b = proxy
    joint = (
        1
        + w * (x + d * y)
        + v * (a + d * b)
        + w * v * (x * a + y * b + d * (x * b + y * a))
    ) / 4
    assert (joint > 0).all()
    return float(np.log(joint).sum())


def select(panels, trained):
    plus, minus, local = [estimate(z, trained) for z in panels]
    l, r = [likelihood(panels[-1], c, trained[0][:, 0]) for c in (plus, minus)]
    p = 1 / (1 + np.exp(np.clip(r - l, -500, 500)))
    return {
        "memory": p * plus + (1 - p) * minus,
        "local": local,
        "old": plus,
        "other": minus,
        "average": 0.5 * (plus + minus),
        "hard": plus if p >= 0.5 else minus,
    }


def trial(seed, k, trained, n=256):
    bank = select(portfolio(seed, k), trained)
    sign = regime(seed)
    return base.trial(seed, k, trained, n, 0.52 * sign, 0.65 * sign, lambda *_: bank)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
