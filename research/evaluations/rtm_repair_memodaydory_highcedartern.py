"""Learn reliability transfer by public site from reference checks."""

import json

import numpy as np
import rtm_repair_memodaydory_driftmeadowkite as h
from rtm_repair_memodaydory_driftmeadowkite import c, f

SEEDS = range(172901001, 172901005)


def deploy(rng, site, n):
    old = rng.choice([-1.0, 1.0], n)
    actual = old * np.where(rng.random(n) < 0.95, 1.0, -1.0) * (1, -1, 0)[site]
    return old, actual


def train(seed, coef, n=8192):
    rng = np.random.default_rng(seed + 18000)
    beta = []
    for site in range(3):
        old, actual = deploy(rng, site, n)
        signal = f.filter3(f.evidence(h.fixture(rng, old), coef))
        mean, j, t = h.fixture(rng, actual, 1)
        alpha, slope = coef[:, j[0]]
        x = mean[0] * signal * slope
        y = t[0] - alpha
        beta.append(float(np.clip(x @ y / (x @ x), -1, 1)))
    return beta


def transfer(prob, beta):
    out = (prob if beta >= 0 else prob[:, ::-1]) * abs(beta)
    out[:, 1] += 1 - abs(beta)
    return out


def trial(seed, k, trained, params, n=2048):
    rng = np.random.default_rng(seed + 16000)
    site = (0, 1, 2, 0)[k // 2]
    old, actual = deploy(rng, site, 2 * n)
    if k >= 6:
        actual = -actual
    lik = f.evidence(h.fixture(rng, old), trained[0])
    mu = f.filter3(lik)
    beta = params[site]
    prob = transfer(h.posterior(lik), beta)
    return h.score(
        seed,
        k,
        n,
        trained,
        actual,
        lik,
        beta * mu,
        prob,
        {"reuse": mu, "reverse": -mu},
        {},
    )


def batch(seed):
    trained = c.fit(seed)
    beta = train(seed, trained[0])
    return [beta, [trial(seed + 100 * k, k, trained, beta) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
