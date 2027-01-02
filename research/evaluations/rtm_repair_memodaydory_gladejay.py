"""Fit a change model only from inspections of past devices."""

import json

import numpy as np
import rtm_repair_memodaydory_beachswift as r

d = r.d
c = d.c
SEEDS = range(62001001, 62001009)
CODES = np.array([1, 2, 4])
SIG = (np.arange(8)[:, None] >> np.arange(3)) & 1
ID = np.argsort(c.LIFE @ CODES)


def norm(x):
    return x / x.sum(-1, keepdims=True)


def law(x, flip=False):
    u, v, w = x.T
    a, b, f = c.LIFE.T[:, :, None]
    da = a ^ (u ^ v)
    db = b ^ (a ^ w)
    df = f ^ (a ^ b ^ (u & w) ^ int(flip))
    return (
        np.where(da, 0.2, 0.8) * np.where(db, 0.2, 0.8) * np.where(df, 0.15, 0.85)
    ).T


def archive(rng, n, missing=False):
    # Only the mismatch bits relative to a witnessed baseline at X are necessary.
    x = rng.integers(2, size=(n, 3))
    prob = law(x)
    latent = (rng.random((n, 1)) > prob.cumsum(1)).sum(1)
    baseline = rng.integers(2, size=(n, 1))
    reports = baseline ^ c.LIFE[latent]
    if missing:
        absent = rng.integers(3, size=n)
        reports[np.arange(n), absent] = -1
    return x, np.where(reports < 0, -1, reports ^ baseline)


def fit(x, y):
    t = x @ CODES
    allowed = ((y[:, None, :] < 0) | (y[:, None, :] == c.LIFE)).all(-1)
    q = np.ones((8, 8)) / 8
    for _ in range(48 if (y < 0).any() else 1):
        z = norm(q[t] * allowed)
        h = np.full((8, 8), 0.5)
        np.add.at(h, t, z)
        q = norm(h)
    return q


def baselines(x, y):
    q = fit(x, y)
    p = q @ c.LIFE
    independent = np.where(c.LIFE[None], p[:, None], 1 - p[:, None]).prod(2)
    pooled = np.bincount(ID[y @ CODES], minlength=8) + 0.5
    return {
        "flat": np.ones((8, 8)) / 8,
        "pool": np.tile(norm(pooled), (8, 1)),
        "triple": q,
        "independent": independent,
    }


def device(rng, n, x, flip):
    record, key = c.wire(rng, n)
    j = int(rng.choice(8, p=law(x[None], flip)[0]))
    return r.small(record), c.simulator(record, key, j)


def panel(rng, e, n=128):
    x = (rng.random((n, 3)) < (0.8 if e == 1 else 0.5)).astype(int)
    z, meta = zip(*(device(rng, e + 5, row, e == 3) for row in x), strict=True)
    read, label = map(np.array, zip(*meta, strict=True))
    z = np.stack(z)
    return (x, z / z.sum((3, 4), keepdims=True)), (read, label)


def decide(p):
    bits = 2 * (p @ c.BITS) > p.sum(1, keepdims=True) + 1.0e-13
    return np.column_stack([bits, p.round(12).argmax(1)])


def mark(p, label, old):
    y = np.column_stack([c.BITS[label], label])
    prev = old == y
    good = decide(p) == y
    return np.concatenate((good, good & ~prev, prev & ~good), 1).sum(0).tolist()


def table(p, z):
    return np.einsum("nl,nlabk->nabk", p, z)


def action(m):
    return m.max(-1).sum(2).round(12).argmax(-1)


def evaluate(z, key, arms):
    read, label = key
    n = len(label)
    row = np.arange(n)
    common = action(table(arms["flat"], z))
    out = {}
    for k, p in arms.items():
        m = table(p, z)
        start = m[:, 0].sum(1)
        old = decide(start)
        ab = (c.LIFE[None, :, :2] == c.READ[read, None, :2]).all(-1)
        post = np.einsum("nl,nlk->nk", norm(p * ab), z[:, :, 0].sum(2))
        plans = {"pre": start, "both": post}
        for name, ix in (("A", 0), ("B", 1), ("common", common), ("own", action(m))):
            plans[name] = norm(m[row, ix, c.READ[read, ix]])
        out[k] = {name: mark(v, label, old) for name, v in plans.items()}
    return out


def trial(seed):
    rng = np.random.default_rng(seed)
    models = baselines(*archive(rng, 1024))
    models["pairs"] = fit(*archive(rng, 1536, True))

    def check(e):
        (x, z), key = panel(rng, e)
        arms = {k: p[x @ CODES] for k, p in models.items()}
        arms["truth"] = law(x, e == 3)
        return evaluate(z, key, arms)

    return [check(e) for e in range(4)]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
