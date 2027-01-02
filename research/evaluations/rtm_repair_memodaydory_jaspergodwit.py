"""Conditional probes with a fixed action. Hessians need not be positive."""

import json
from fractions import Fraction as Q

import numpy as np

SEEDS = range(99901001, 99901009)


def unit(x):
    return x / x.sum(-1, keepdims=True)


def exact():
    p = Q(4, 5)
    q = p * Q(1, 5) / ((1 - p) * Q(4, 5) + p * Q(1, 5))
    curve = p * (1 - p) - q * (1 - q)
    before, after = Q(9, 20), Q(11, 20)
    ratio = (after / before) ** 11 * ((1 - after) / (1 - before)) ** 9
    true = [Q(k, 20) for k in (1, 5, 8, 6)]

    def score(rate):
        first = Q(7, 10)
        prob = [a * b for a in (1 - first, first) for b in (1 - rate, rate)]
        return true[prob.index(max(prob))]

    return [str(t) for t in (q, p - q, curve, ratio, score(before), score(after))]


def select(prob, j, y):
    if np.any((y < -1) | (y > 2)):
        raise ValueError("unsupported response")
    mask = y == 2
    out = prob[np.arange(len(j)), j, np.where(mask, 1, y + 1)]
    return np.where(mask[:, None], 1.0, out)


def posterior(p, f, theta):
    log = np.log(p) + f @ theta
    return unit(np.exp(log - log.max()))


def loss(p, f, theta, lik):
    a = posterior(p, f, theta)
    b = unit(a * lik)
    grad = (a - b) @ f

    def cov(x):
        z = f - x @ f
        return z.T @ (x[:, None] * z)

    return -np.log(a @ lik), grad, cov(a) - cov(b)


def trial(seed):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(96))
    a = rng.choice([-1.0, 1.0], (96, 4))
    f = np.column_stack((a, a * np.roll(a, -1, 1)))
    theta = rng.normal(0, 0.25, 8)
    prob = rng.dirichlet(np.ones(3), (1, 8, 96)).swapaxes(-1, -2)
    act = rng.integers(8, size=1)
    assert np.allclose(prob.sum(2), 1, atol=1e-14, rtol=0)
    assert abs(sum(prob[0, act[0]] @ posterior(p, f, theta)) - 1) < 1e-14
    errors = []
    for y in (-1, 0, 1, 2):
        lik = select(prob, act, np.array([y]))[0]
        other = prob.copy()
        other[:, np.arange(8) != act[0]] = 1 / 3
        np.testing.assert_array_equal(lik, select(other, act, np.array([y]))[0])
        ll, g, h = loss(p, f, theta, lik)
        if y == 2:
            assert max(abs(ll), abs(g).max(), abs(h).max()) < 1e-14
        if y == 0:
            assert ll > 0 and abs(g).max() > 1e-8
        step = 1e-5
        for i, e in enumerate(step * np.eye(8)):
            plus, high, _ = loss(p, f, theta + e, lik)
            minus, low, _ = loss(p, f, theta - e, lik)
            errors.append(
                [
                    abs((plus - minus) / (2 * step) - g[i]),
                    np.max(abs((high - low) / (2 * step) - h[:, i])),
                ]
            )
    peak = np.max(errors, axis=0)
    assert peak.max() < 1e-8
    return peak.tolist()


def study(seeds=SEEDS):
    return {"exact": exact(), "checks": [trial(s) for s in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
