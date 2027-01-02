"""One logged action per resolved calibration case, then one chosen action per new tool."""

import json

import numpy as np
import rtm_repair_memodaydory_windmartin as w

h, c, g = w.h, w.c, w.g
SEEDS = range(67101001, 67101013)
NUM = (0, 8, 32, 64)


def data(rng, m, d, n):
    o, z = g.panel(rng, 3, n)
    y = o.events[:, :2].copy()
    if d == 1:
        y[:, :, 2] ^= 1
    if d == 2:
        y[:, :, 2] = rng.integers(2, size=(n, 2))
    alt = y.copy()
    alt[:, :, 2] ^= 1
    return o, z, np.stack([c.infer(m, v)["avg"] for v in (y, alt, y[:, :0])])


def weight(logs):
    p = np.exp(logs - logs.max())
    return p / p.sum()


def calibrate(rng, m, d):
    o, z, x = data(rng, m, d, 64)
    a = rng.integers(2, size=64)
    y = g.probe(o, z, a)
    v = x[:, np.arange(64), a, y]
    posterior = v / v.sum(2, keepdims=True)
    key = c.resolved(o, z)
    scores = np.log(posterior[:, np.arange(64), key])
    return np.stack([weight(scores[:, :n].sum(1)) for n in NUM])


def group(rng, m, l, d):
    weights = calibrate(rng, m, d)
    o, z, x = data(rng, m, d, 256)
    link = h.links(o, l)["blend"]
    estimates = []
    for v in np.vstack((np.eye(3), weights)):
        j = np.einsum("k,kbaij->baij", v, x)
        _a, _y, belief = c.act(o, z, j)
        estimates.append(
            (c.decide(h.blend(link, belief))[:, 2], c.decide(belief)[:, 2])
        )
    key = c.resolved(o, z)
    raw = g.target(o, z) @ np.array([2, 1])
    counts = [[int((p == raw).sum()), int((q == key).sum())] for p, q in estimates]
    return {
        "hits": counts,
        "top": weights.argmax(1).tolist(),
        "weights": weights.round(9).tolist(),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    m = c.fit(rng)
    l = h.fit_link(rng)
    return [group(rng, m, l, d) for d in range(3)]


def study(seeds=SEEDS):
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
