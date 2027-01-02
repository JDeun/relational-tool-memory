"""Learning trust with one A and one B per timestamp across four competing slots."""

import json

import numpy as np
import rtm_repair_memodaydory_emberprion as a

l, w, d, r, s = a.l, a.w, a.d, a.r, a.s
SEEDS = range(72301001, 72301007)
POLICY = ("repeat", "move", "random", "info")


def slope(h, v, f, likelihood):
    den = (h * likelihood).sum(1)
    p = (h * likelihood * f).sum(1) / den
    dv = (v * likelihood * (f - p[:, None])).sum(1) / den
    return np.column_stack((p, dv))


def amount(b):
    p, dv = b.T
    return dv * dv / (p * (1 - p))


def terms(b, y):
    p, dv = b.T
    return np.column_stack((dv * (y - p), dv**2))


def draw(rng, n, mode=None):
    hist, z, o, y, _ = l.draw(rng, n, mode)
    t = np.arange(l.T)[None, :]
    first = (rng.integers(4, size=(n, 1)) + t) % 4
    rows = 4 * np.arange(n)[:, None]
    ids = [((rows + (first + i) % 4) * l.T + t).ravel() for i in (0, 1)]
    return hist, z, o, y, ids, rng.integers(2, size=n * l.T).astype(bool)


def measure(hist, z, idx, which):
    return w.probe(s.take(hist, idx), s.take(z, idx), np.full(len(idx), which))


def collect(m, stream, policy):
    hist, z, o, _, (i, j), coins = stream
    reading = measure(hist, z, i, 0)
    h, v = l.g.signal(m, hist)
    freq = m[0][1][d.strata(hist)]
    prior = np.ones_like(h[i])
    a0 = slope(h[i], v[i], freq[i, 0, 1], prior)
    repeat = slope(h[i], v[i], freq[i, 1, 1], freq[i, 0, reading])
    move = slope(h[j], v[j], freq[j, 1, 1], prior)
    choose = {
        "repeat": np.ones_like(coins),
        "move": np.zeros_like(coins),
        "random": coins,
        "info": amount(repeat) > amount(move),
    }[policy]
    k = np.where(choose, i, j)
    second = measure(hist, z, k, 1)
    assert len(i) == len(k) == len(hist.x) // 4
    assert np.array_equal(k % l.T, i % l.T)
    ev = np.zeros((len(hist.x), 3))
    ev[i, :2] = terms(a0, reading)
    ev[k, :2] += terms(np.where(choose[:, None], repeat, move), second)
    ev = ev.reshape(-1, 4, l.T, 3).transpose(0, 2, 1, 3).copy()
    return (ev, *l.g.signal(m, o)), int(choose.sum())


def train(rng):
    m = r.train(rng)
    stream = draw(rng, 512)
    data, _ = collect(m, stream, "random")
    y = stream[3].change @ r.KEY
    return m, data, y


def trial(seed):
    rng = np.random.default_rng(seed)
    m, data, key = train(rng)
    coef = a.fit(data, key)
    out = []
    for mode in range(len(l.TEST)):
        stream = draw(rng, 128, mode)
        batch = l.Device(None, stream[2])
        row = {}
        for policy in POLICY:
            features, n = collect(m, stream, policy)
            probs = a.predict(features, coef)
            scores = a.evaluate(
                m, batch, stream[3], {k: probs[k] for k in ("old", "joint", "decay")}
            )
            row[policy] = dict(repeat=n, **scores)
        out.append(row)
    return out


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
