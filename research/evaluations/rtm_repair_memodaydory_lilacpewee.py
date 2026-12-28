"""Identify reset parameters under known contrast, then test a scalar read."""

import json
from fractions import Fraction as Q

import numpy as np

SEEDS = range(112701001, 112701009)


def inverse(x, y, z):
    if x == y:
        return None
    h = (x - 2 * y + z) / (x - y)
    return 1 - x, h, 1 - (x - y) / (h * x)


def moment(e, h, r):
    return [(1 - e) * (r + (1 - r) * (1 - h) ** t) for t in range(3)]


def exact():
    n = 0
    for e in range(5):
        for h in range(5):
            for r in range(5):
                p = tuple(Q(a, 4) for a in (e, h, r))
                got = inverse(*moment(*p))
                assert got == (None if e == 4 or h == 0 or r == 4 else p)
                n += got is not None
    assert moment(Q(1, 2), 1, 1) == moment(Q(1, 2), 0, 0)
    assert Q(1, 2) * abs(-1) + Q(1, 2) * abs(1) > abs(Q(1, 2) * (-1 + 1))
    return n


def norm(x):
    return x / x.sum(-1, keepdims=True)


def trial(seed):
    rng = np.random.default_rng(seed)
    errs = []
    for _ in range(128):
        e, h, r = rng.uniform(0.05, 0.95, size=3)
        w = rng.dirichlet(np.ones(35))
        J = np.eye(35)[[0]].T @ np.eye(35)[[0]]
        v = (np.eye(35)[0] - w[0]) / (1 - w[0])
        means = []
        for _t in range(3):
            means.append((1 - e) * (J.sum(0) @ v))
            m = J.sum(1)
            J = (1 - h) * J + h * ((1 - r) * np.outer(m, w) + r * np.diag(m))
        q = rng.dirichlet(np.ones(35))
        L, reply = rng.uniform(0.001, 3, size=(2, 35))
        Z = q @ L
        t = (1 - e) * Z / (e + (1 - e) * Z)
        direct = e + (1 - e) * L
        scalar = 1 - t + t * L / Z
        errs.append(
            [
                max(abs(np.array(inverse(*means)) - [e, h, r])),
                max(abs(norm(q * direct) - q * scalar)),
                max(abs(norm(q * reply * direct) - norm(norm(q * reply) * scalar))),
            ]
        )
    assert np.max(errs) < 1.0e-10
    return np.max(errs, axis=0).tolist()


def study(seeds=SEEDS):
    return {"interior": exact(), "errors": [trial(s) for s in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
