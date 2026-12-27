"""Learn cross-history likelihood factors without teacher signals."""

import json
from itertools import product

import numpy as np

SEEDS = range(47901001, 47901004)
N = (256, 4096, 65536)
WORLDS = (
    (0.75, 0.75, (1, 3, 2)),
    (0.875, 0.625, (4, 1, 2)),
    (0.625, 0.5, (2, 1, 4)),
    (0.875, 0.875, (1, 1, 5)),
)
R = np.asarray(list(product((1, -1), repeat=6)))


def norm(v):
    return v / v.sum(axis=0)


def sign(x):
    return np.where(x >= 0, 1, -1)


def encode(x):
    return (x < 0) @ np.array([32, 16, 8, 4, 2, 1])


def generate(rng, law, n):
    v, e, w = law
    jump = rng.choice((2, 3, 4), p=norm(np.array(w)), size=n)
    u = rng.choice((1, -1), size=(n, 2))
    raw = []
    for j in range(7):
        if j:
            u *= np.where(rng.random((n, 2)) < (1 + v) / 2, 1, -1)
            u[jump == j] *= -1
        if j < 6:
            raw.append(u * np.where(rng.random((n, 2)) < (1 + e) / 2, 1, -1))
    return np.stack(raw, 2), u


def model(v, e, pi):
    a = b = np.ones((64, 3)) * 0.5
    for j in range(6):
        if j:
            avg = (a + b) / 2
            delta = (a - b) * v / 2 * np.where(np.arange(2, 5) == j, -1, 1)
            a, b = avg + delta, avg - delta
        a = a * (1 + e * R[:, j, None]) / 2
        b = b * (1 - e * R[:, j, None]) / 2
    return norm(np.array(pi)), a + b, v * (a - b)


def factors(x):
    d = max(float((x[:, :, 0] * x[:, :, 1]).mean()), 1 / 32)
    v = float(
        np.clip(
            np.sqrt(max(0.0, -float((x[:, :, 1] * x[:, :, 4]).mean()) / d)),
            1 / 8,
            63 / 64,
        )
    )
    e = float(np.clip(np.sqrt(d / v), 1 / 8, 63 / 64))
    adj = x[:, :, 1:4] * x[:, :, 2:5]
    weight = (adj.sum(2, keepdims=True) - adj) / (2 * d)
    pi = norm(np.maximum(weight.mean((0, 1)), 1 / 128))
    hist = np.zeros((64, 3))
    np.add.at(hist, encode(x).reshape(-1), weight[:, ::-1].reshape(-1, 3))
    freq = np.maximum(hist + hist[::-1], 0) + 1.0e-10
    l = norm(freq)
    other = l[np.arange(64) ^ 1]
    m = v * R[:, -1:] * (e * (l + other) + (l - other) / e) / 2
    m = np.clip(m, -v * l, v * l)
    assert np.array_equal(l, l[::-1]) and np.array_equal(m, -m[::-1])
    return (pi, l, m), model(v, e, pi), (v, e)


def matrix(f):
    pi, l, m = f
    return (m * pi) @ l.T


def solo(f):
    pi, _l, m = f
    return np.broadcast_to((m @ pi)[:, None], (64, 64))


def truth(law):
    pi, l, m = model(*law)
    z = (l * pi) @ l.T
    a = 0.5 * (m * pi) @ l.T
    c = (m * pi) @ m.T
    assert abs(z.sum() - 1) < 1e-10
    return z, a, c


def critical(a):
    return (a.min(1) < -1e-13) & (a.max(1) > 1e-13)


def grade(target, pred, base):
    z, a, c = target
    x, y = pred, pred.T
    hit = (z + x * a) / 2
    pair = (z + x * a + y * a.T + x * y * c) / 4
    diff = x != base
    fix = hit * diff
    lost = (z - hit) * diff
    hard = critical(a)
    assert abs(hit.sum() - ((z + base * a) / 2).sum() - fix.sum() + lost.sum()) < 1e-10
    return [
        float(v)
        for v in (
            hit.sum(),
            pair.sum(),
            fix.sum(),
            lost.sum(),
            fix[hard].sum(),
            lost[hard].sum(),
            z[hard].sum(),
        )
    ]


def stats(target, f):
    only = sign(solo(f))
    return [grade(target, sign(v), only) for v in (solo(f), matrix(f))]


def trial(seed):
    rng = np.random.default_rng(seed)
    output = []
    for law in WORLDS:
        observed = generate(rng, law, N[-1])[0]
        t = truth(law)
        rows = []
        for n in N:
            cross, fit, params = factors(observed[:n])
            rows.append(
                {
                    "n": n,
                    "params": params,
                    "prior": fit[0].tolist(),
                    "instrument": stats(t, cross),
                    "direct": stats(t, fit),
                }
            )
        output.append({"truth": stats(t, model(*law)), "rows": rows})
    return {"seed": seed, "env": output}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
