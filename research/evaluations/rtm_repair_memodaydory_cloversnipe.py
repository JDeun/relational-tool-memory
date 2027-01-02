"""New tool wiring, conditional sensor errors, and one action per historical incident."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_hollyswift as h

g, c = h.g, h.c
SEEDS = range(67501001, 67501009)
EPS = (0.5, 0.1, 0.02, 0.0)


class World(NamedTuple):
    rule: np.ndarray
    change: np.ndarray
    block: np.ndarray
    original: np.ndarray
    draw: np.ndarray
    error: np.ndarray


class Log(NamedTuple):
    action: np.ndarray
    propensity: np.ndarray
    reading: np.ndarray


def flags(o):
    return (o.x[:, 0] >> 1) & 1, (o.x[:, 1] >> 2) & 1, o.events[:, 0, 1]


def preference(o):
    return (flags(o)[0] == o.events[:, 0, 2]).astype(int)


def reliability(o):
    u, v, s = flags(o)
    return (u == v).astype(int) ^ s


def prop(o, eps):
    return np.where(preference(o), 1.0 - eps, eps)


def align(o):
    same = h.family(o)
    return np.take_along_axis(o.x[:, :2], same, axis=1)


def measure(change, coin, error):
    return change ^ (coin < np.where(change, error[:, 1], error[:, 0]))


def panel(rng, e, b):
    o, t = g.panel(rng, e, b)
    o = o._replace(events=o.events[:, :2].copy())
    change = np.array([[0, 0], [1, 0], [1, 1]])[t.cause]
    change[:, 1] |= (t.cause == 0) & (rng.random(b) < 0.2)
    differs = (((o.targets ^ align(o)) >> 3) & 3) == 3
    cross = (o.targets & 1) != ((o.targets >> 1) & 1)
    block = differs & (rng.random((b, 2)) < np.where(cross & (e == 3), 0.75, 0.25))
    high = reliability(o)
    rates = np.array(
        [[0.04, 0.09], [0.27, 0.31]] if e != 3 else [[0.09, 0.13], [0.25, 0.28]]
    )
    actual = o.y[:, 0] ^ change[:, 0]
    stored = o.y[:, 0] ^ measure(actual ^ o.y[:, 0], rng.random(b), rates[1 - high])
    return o, World(t.rule, change, block, stored, rng.random(b), rates[high])


def pool(rng, n):
    pairs = [panel(rng, e, n) for e in range(3)]

    def merge(j, cls):
        return cls(
            *(np.concatenate(v) for v in zip(*(p[j] for p in pairs), strict=True))
        )

    return merge(0, g.View), merge(1, World)


def fire(o, z):
    change = np.take_along_axis(z.change, h.family(o), axis=1)
    return g.values(z.rule, o.targets) ^ (change & ~z.block)


def probe(o, z, a):
    assert a.shape == (len(o.x),) and np.isin(a, (0, 1)).all()
    y = np.empty(len(a), int)
    i = np.flatnonzero(a == 0)
    if len(i):
        y[i] = z.original[i] ^ o.y[i, 0]
    j = np.flatnonzero(a == 1)
    if len(j):
        raw = z.rule[j, o.x[j, 1]] ^ z.change[j, 1]
        y[j] = measure(raw ^ o.y[j, 1], z.draw[j], z.error[j])
    return y


def log(o, z, u, eps):
    p = prop(o, eps)
    a = (u < p).astype(int)
    return Log(a, np.where(a, p, 1 - p), probe(o, z, a))


def trial(rng, e, b=256):
    o, z = panel(rng, e, b)
    assert not np.any(o.x[:, :, None] == o.targets[:, None, :])
    y = fire(o, z)
    v = np.take_along_axis(z.change, h.family(o), axis=1)
    before = g.values(z.rule, o.targets)
    assert np.array_equal(y ^ before, v * (~z.block))
    u = rng.random(b)
    out = []
    for eps in EPS:
        a, p, r = log(o, z, u, eps)
        assert (p > 0).all()
        high = a != reliability(o)
        bad = r != z.change[np.arange(b), a]
        out.append(
            [
                int((a != preference(o)).sum()),
                int(high.sum()),
                int((high & bad).sum()),
                int((~high & bad).sum()),
            ]
        )
    return {
        "records": out,
        "changes": np.bincount(z.change @ np.array([2, 1]), minlength=4).tolist(),
        "blocked": int((v * z.block).sum()),
    }


def study(seeds=SEEDS):
    def run(rng):
        return [trial(rng, e) for e in range(4)]

    return [run(np.random.default_rng(i)) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
