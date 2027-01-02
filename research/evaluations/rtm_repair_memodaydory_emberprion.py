"""Delayed sufficient statistics and strong stationary and time-sensitive controls."""

import json

import numpy as np
import rtm_repair_memodaydory_limejay as l

s, r, w, d, c, g = l.s, l.r, l.w, l.d, l.c, l.g
SEEDS = range(71501001, 71501009)
STABLE = (0, 1, 4, 5)


def evidence(m, log, cutoff=l.T):
    h, v = g.signal(m, log.view)
    i = (log.arrived > 0) & (log.arrived <= cutoff)
    f = m[0][1][d.strata(log.view), log.action, 1]
    z = (f * v).sum(1)
    n = z * (log.reading - (h * f).sum(1))
    u = z * z
    y = np.eye(4)[log.confirmed[i] @ r.KEY]
    n[i] = (v[i] * (y - h[i])).sum(1)
    u[i] = (v[i] ** 2).sum(1)
    return (
        np.column_stack((n, u, i))
        .reshape(-1, 4, l.T, 3)
        .transpose(0, 2, 1, 3)[:, :cutoff]
        .copy()
    )


def data(m, b):
    return evidence(m, b.past), *g.signal(m, b.query)


def quadratic(x):
    a, b = np.triu_indices(x.shape[1])
    return np.column_stack((np.ones(len(x)), x, x[:, a] * x[:, b]))


def views(e):
    other = (e.sum(2, keepdims=True) - e) / 3
    both = (
        np.concatenate((e, other), axis=3)
        .transpose(0, 2, 1, 3)
        .reshape(-1, e.shape[1], 6)
    )

    def dec(k):
        return (both * (k ** np.arange(e.shape[1] - 1, -1, -1))[None, :, None]).sum(1)

    x = dec(1.0)
    return {
        "constant": np.ones((len(x), 1)),
        "local": quadratic(x[:, :2]),
        "whole": quadratic((x[:, :2] + 3 * x[:, 3:5]) / 4),
        "joint": quadratic(x[:, [0, 1, 3, 4]]),
        "linear": np.column_stack((np.ones(len(x)), both.reshape(len(x), -1))),
        "decay": quadratic(np.column_stack((dec(0.5), dec(0.8), x))),
    }


def target(h, v, key):
    return (v * (np.eye(4)[key] - h)).sum(1), (v * v).sum(1)


def ridge(x, n, u, penalty=1.0):
    return np.linalg.solve(
        x.T @ (x * u[:, None]) + penalty * np.eye(x.shape[1]), x.T @ n
    )


def fit(inputs, key):
    e, h, v = inputs
    n, u = target(h, v, key)
    return {k: ridge(x, n, u) for k, x in views(e).items()}


def predict(inputs, coef):
    e, h, v = inputs
    out = {k: c.norm(h + v * (x @ coef[k])[:, None]) for k, x in views(e).items()}
    return dict(old=h + v, hide=h, **out)


def train(rng):
    m = r.train(rng)
    b, z = l.batch(rng, 512)
    inputs = data(m, b)
    key = z.change @ r.KEY
    return (m, fit(inputs, key)), inputs, key


def evaluate(m, b, z, p):
    return s.evaluate(m, b, z, p)


def trial(seed):
    rng = np.random.default_rng(seed)
    (m, coeff), _, _ = train(rng)
    out = []
    for mode in range(len(l.TEST)):
        b, z = l.batch(rng, 128, mode)
        out.append(evaluate(m, b, z, predict(data(m, b), coeff)))
    return out


def study(seeds=SEEDS):
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
