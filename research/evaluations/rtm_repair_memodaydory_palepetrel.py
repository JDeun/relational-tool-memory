"""Redistribute away mass without a dense tensor of conditional kernels."""

import json

import numpy as np

SEEDS = range(114301001, 114301009)


def prepare(w):
    n = len(w)
    off = 1 - np.eye(n)
    rem = 1 - w
    z = rem[:, None] - w
    ok = z > 1.0e-14
    valid = rem > 1.0e-14
    to = off * w / np.where(valid, rem, 1)[:, None]
    return np.arange(n), w, valid, to, off * ok / np.where(ok, z, 1), off * ok


def step(s, aux, d, b, r):
    i, w, valid, to, inv, movable = aux
    home = s[..., i, i]
    leave = home * d * valid
    back = (s.sum(-1) - home) * b
    h = s * inv
    share = (h.sum(-1, keepdims=True) - h) * w
    out = leave[..., None] * to + (1 - b) * (s + r * (share - s * movable))
    out[..., i, i] = home - leave + back
    return out


def dense(s, w, d, b, r):
    out = np.zeros_like(s)
    for a, row in enumerate(s):
        for c, x in enumerate(row):
            p = w.copy()
            p[[a, c]] = 0
            if p.sum() == 0:
                p[c] = 1
            p /= p.sum()
            if a == c:
                out[a, c] += x * (1 - d)
                out[a] += x * d * p
            else:
                out[a, a] += x * b
                out[a, c] += x * (1 - b) * (1 - r)
                out[a] += x * (1 - b) * r * p
    return out


def utility(rng):
    q = rng.dirichlet(np.ones(8))
    t = rng.choice([-1, 1], (8, 4))
    rate = rng.random((8, 2))
    mu = rng.uniform(-1, 1, (2, 4, 8))
    mass = q * rate.T
    a = mass @ t
    timeout = q @ t - a
    u = (mass[:, None] * mu) @ t
    h = (mass * np.max(abs(mu), axis=1)) @ abs(t)
    safe = abs(a) > h + 1e-12
    oracle = abs(timeout[:, None]) + (abs(a[:, None] + u) + abs(a[:, None] - u)) / 2
    compact = abs(timeout[:, None]) + np.maximum(
        abs(a[:, None]), abs(u) * ~safe[:, None]
    )
    return (
        int(safe.sum()),
        float(abs(compact - oracle).max()),
        int((abs(u) > abs(a[:, None]) + 1.0e-10).sum()),
    )


def trial(seed):
    rng = np.random.default_rng(seed)
    errors = []
    counts = np.zeros(2, dtype=int)
    for j in range(32):
        n = 35 if j == 0 else 7
        w = (
            rng.dirichlet(np.ones(n))
            if j < 30
            else np.r_[np.full(j - 29, 1 / (j - 29)), np.zeros(n - (j - 29))]
        )
        s = rng.dirichlet(np.ones(n * n)).reshape(n, n)
        par = rng.random(3)
        out = step(s, prepare(w), *par)
        ref = dense(s, w, *par)
        skipped, e, bad = utility(rng)
        counts += [skipped, bad]
        errors.extend([abs(out - ref).max(), abs(out.sum(1) - s.sum(1)).max(), e])
        assert out.min() >= -1e-12
    assert max(errors) < 1.0e-10
    return {"error": float(max(errors)), "counts": counts.tolist()}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
