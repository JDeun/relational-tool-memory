"""Separate delayed trust, sign certificates, and state preservation."""

import json
from fractions import Fraction as F

import numpy as np

SEEDS = range(115901001, 115901009)


def mix(h, r):
    return 1 + h * (r - 1)


def update(h, r):
    return F(1, 20) + F(9, 10) * h * r / mix(h, r)


def exact():
    c = F(1, 2)
    h = update(c, 3)
    assert h == F(29, 40)
    up, down = [mix(h, r) / mix(c, r) for r in (3, F(1, 3))]
    assert up == F(49, 40) and down == F(31, 40)
    assert c < update(h, 1) < h
    # No response by deadline has its own likelihood.
    rates = [F(1, 4), F(3, 4)]
    prob = sum(c * (1 - v) for v in rates)
    post = c * (1 - rates[0]) / prob
    assert post == F(3, 4)
    key = np.array([1.0, 0.0])
    state = np.outer(key, [1.0, 2.0])
    assert not (np.array([0.0, 1.0]) @ state).any() and (key @ state).any()
    return list(map(str, (h, up, down, post)))


def bound(gain, out, head):
    proj = gain[:, None] * (out.T @ head)
    return 2 * np.linalg.norm(proj.reshape(2, 4, -1), axis=1).sum(0)


def trial(seed):
    rng = np.random.default_rng(seed)
    counts = np.zeros(3, int)
    gap = 0.0
    for _ in range(128):
        h, c, r = rng.random(3)
        r = 4 * r
        assert (mix(h, r) > mix(c, r)) == ((h - c) * (r - 1) > 0)
        x = rng.normal(size=(16, 8))
        gain = rng.uniform(0.5, 1.5, 8)
        out = rng.normal(size=(8, 8)) * rng.uniform(0.001, 0.35)
        head = rng.normal(size=(8, 6))
        u = rng.normal(size=(16, 2, 4))
        u = u / np.sqrt(1.0e-5 + np.mean(u * u, axis=2, keepdims=True))
        delta = (u.reshape(16, 8) * gain) @ out.T @ head
        pre = x @ head
        limit = bound(gain, out, head)
        safe = abs(pre) > limit + 1e-10
        gap = max(gap, float((abs(delta) - limit).max()))
        assert np.array_equal(np.sign(pre[safe]), np.sign((pre + delta)[safe]))
        counts += [
            int(safe.sum()),
            int(safe.all(1).sum()),
            int((np.sign(pre) != np.sign(pre + delta)).sum()),
        ]
    assert gap < 1.0e-10
    return {"counts": counts.tolist(), "excess": gap}


def study(seeds=SEEDS):
    return {"exact": exact(), "rows": [trial(s) for s in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
