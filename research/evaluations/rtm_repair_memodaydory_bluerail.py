"""Learn a common polarity from planted errors before asking about a repair."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_snowgrebe as t

SEEDS = range(49501001, 49501004)
LAWS = (
    (0.8, 0.7, 0.8, 0.75),
    (0.25, 0.85, 0.9, 0.8),
    (0.6, 0.4, 0.75, 0.7),
    (0.95, 0.85, 0.65, 0.6),
)
OBS = np.array(list(product((1, -1), repeat=6)))
TRUTH = np.eye(3, dtype=bool)
PHYSICAL = np.repeat([[2 * t.bit(k, i) - 1 for i in t.C] for k in t.C], 2, axis=1)


def index(r):
    return (r < 0) @ np.array([32, 16, 8, 4, 2, 1])


def sample(rng, law, n, plant=False):
    u, *a = law
    k = np.arange(n) % 3 if plant else rng.integers(3, size=n)
    shift = np.where(rng.random((n, 1)) < (1 + u) / 2, 1, -1)
    noise = np.where(rng.random((n, 6)) < (1 + np.repeat(a, 2)) / 2, 1, -1)
    return PHYSICAL[k] * shift * noise, k


def density(law):
    u, *a = law
    obs = OBS[:, None, :] * PHYSICAL[None, :, :] * np.repeat(a, 2)
    pos = ((1 + obs) / 2).prod(2)
    neg = ((1 - obs) / 2).prod(2)
    z = ((1 + u) * pos + (1 - u) * neg) / 6
    assert np.max(np.abs(z.sum(0) - 1 / 3)) < 1.0e-10
    return z


def post(z):
    return z / z.sum(1, keepdims=True)


def estimate(r, k):
    e = r * PHYSICAL[k]
    pair = (e[:, ::2] * e[:, 1::2]).mean(0)
    a = np.sqrt(np.clip(pair, 1 / 64, (63 / 64) ** 2))
    mu = e.reshape(-1, 3, 2).mean((0, 2))
    u = float(np.clip((mu @ a) / (a @ a), -63 / 64, 63 / 64))
    return np.r_[u, a], np.r_[1.0, np.clip(mu, -63 / 64, 63 / 64)]


def fit(r, k):
    joint, solo = estimate(r, k)
    hist = np.bincount(3 * index(r) + k, minlength=192).reshape(64, 3)
    return {
        "common": post(density(joint)),
        "independent": post(density(solo)),
        "counts": post(hist + 0.5),
        "prior": np.full((64, 3), 1 / 3),
    }


def grade(m, prob, baseline):
    w = m[:, :, None] / 3
    y = TRUTH[None, :, :]
    pred = prob[:, None, :] > 0.5
    success = pred == y
    different = pred != (baseline[:, None, :] > 0.5)
    count = success.sum(2)
    hold = np.abs(prob[:, None, :] - 0.5) <= 0.25
    hit = (success * w).sum()
    both = (m * count * (count - 1) / 6).sum()
    fixed = (w * different * success).sum()
    lost = (w * different * ~success).sum()
    loss = (w * np.where(hold, 0.25, ~success)).sum()
    assert (
        abs(hit - fixed + lost - (w * ((baseline[:, None, :] > 0.5) == y)).sum())
        < 1.0e-10
    )
    return [float(s) for s in (hit, both, loss, fixed, lost, (w * hold).sum())]


def asks(rng, n):
    i = rng.integers(3, size=n)
    return np.stack((i, (i + rng.integers(1, 3, size=n)) % 3), 1)


def sampled(v, x, k, q):
    correct = (v[index(x)[:, None], q] > 0.5) == (q == k[:, None])
    return [float(correct[:, 0].mean()), float(correct.all(1).mean())]


def trial(seed):
    rng = np.random.default_rng(seed)
    env = []
    for law in LAWS:
        x, k = sample(rng, law, 4096)
        q = asks(rng, len(k))
        m = density(law)
        rows = []
        for n in (48, 768):
            r, a = sample(rng, law, n, True)
            v = fit(r, a)
            v["truth"] = post(m)
            rows.append(
                {
                    name: grade(m, p, v["independent"]) + sampled(p, x, k, q)
                    for name, p in v.items()
                }
            )
        env.append(rows)
    return {"seed": seed, "env": env}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
