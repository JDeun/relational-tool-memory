"""Logged rewards with disjoint reader and policy fitting before any evaluation action."""

import json

import numpy as np
import rtm_repair_memodaydory_honeyrail as d

h, c, w = d.h, d.c, d.w
SEEDS = range(67901001, 67901009)


def features(o, p, l):
    a = d.quality(p["avg"], l)
    delta = a[:, 1] - a[:, 0]
    q = np.column_stack([d.quality(p[k], l) for k in ("fact", "direct")])
    x = h.features(o)
    f = h.family(o)
    strength = np.take_along_axis(abs(x[:, :, 0]), f, 1)
    z = np.column_stack(
        (
            a,
            delta,
            abs(delta),
            q,
            c.quality(p["avg"]),
            strength,
            strength**2,
            x[:, :, :4].reshape(len(a), 8),
            f * 2 - 1,
        )
    )
    return np.column_stack((d.design(o), z)), a


def logged(m, o, z, record):
    p, l = d.decode(m, o)
    a, pr, y = record
    pred, _ = d.predict(p["avg"], l, a, y)
    hit = (pred[:, 2] == w.fire(o, z) @ np.array([2, 1])).astype(float)
    x, q = features(o, p, l)
    return x, q, a, pr, hit


def target(t, floor=0.0):
    _, q, a, pr, y = t
    return (2 * a - 1) * (y - q[np.arange(len(y)), a]) / np.maximum(pr, floor)


def fit(t):
    x, _q, a, pr, y = t
    rewards = np.stack([c.ridge(x[a == j], y[a == j], 128) for j in (0, 1)])
    return {
        "dr": c.ridge(x, target(t), 128),
        "clip": c.ridge(x, target(t, 0.1), 128),
        "ips": c.ridge(x, (2 * a - 1) * y / pr, 128),
        "group": rewards[1] - rewards[0],
    }


def actions(weights, o, p, l):
    out = d.plans(p, l)
    x, q = features(o, p, l)
    gap = q[:, 1] - q[:, 0]
    for k, b in weights.items():
        val = x @ b
        if k in ("dr", "clip"):
            val += gap
        out[k] = (val > 1.0e-12).astype(int)
    out["rotated_dr"] = np.roll(out["dr"], 1)
    out["preferred"] = w.preference(o)
    return out


def train(rng, eps=0.1, n=1024):
    m = d.train(rng, n, eps)
    o, z = w.pool(rng, n)
    r = w.log(o, z, rng.random(len(o.x)), eps)
    t = logged(m, o, z, r)
    return m, o, t, fit(t)


def evaluate(system, o, z):
    m, b = system
    p, l = d.decode(m, o)
    a = actions(b, o, p, l)
    return d.score(o, z, a, d.observe(o, z, p, l, a))


def trial(seed):
    rng = np.random.default_rng(seed)
    o, z = w.pool(rng, 1024)
    u = rng.random(len(o.x))
    obs, state = w.pool(rng, 1024)
    coin = rng.random(len(obs.x))
    systems = []
    for e in w.EPS:
        m = d.fit(o, z, w.log(o, z, u, e))
        t = logged(m, obs, state, w.log(obs, state, coin, e))
        systems.append((m, fit(t)))

    def group(e):
        data = w.panel(rng, e, 128)
        return [evaluate(system, *data) for system in systems]

    return [group(e) for e in range(4)]


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
