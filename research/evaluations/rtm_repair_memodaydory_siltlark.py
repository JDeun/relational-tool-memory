"""Observed risk of a component changes the distribution of conditional mechanisms."""

import json

import numpy as np
import rtm_repair_memodaydory_gladejay as g

c = g.c
SEEDS = range(62401001, 62401009)
SIZES = (8, 10, 11, 12)


def weighted(record, part):
    h, k = c.candidates(record)
    risk = 1 + 15 * ((k & part) > 0)
    settings = np.column_stack((np.tile(record[4], (4, 1)), record[3]))

    def compress(m, w):
        tags = c.apply(m[:, None, None], settings) @ [1, 2, 4]
        y = np.zeros((4, 8), np.int64)
        np.add.at(y, (np.arange(4)[None, :], tags), w)
        return y

    x = compress(h, 1)
    y = compress(k, risk[:, None])
    mask = 5 * c.LIFE[:, 1] + 2 * c.LIFE[:, 2]
    need = np.arange(8)[None, :, None] ^ (
        mask[:, None, None] & np.arange(8)[None, None, :]
    )
    probe = np.einsum("pijk,pk->ipj", x[:, need], y).reshape(8, 4, 2, 4)
    fixed = probe[:, 0].sum(1)[:, None, None, :] * (
        c.LIFE[:, :2, None, None] == np.arange(2)[None, None, :, None]
    )
    return np.concatenate((fixed, probe), 1), k, risk


def sample(rng, n, x, plain):
    rec, (h, _) = c.wire(rng, n)
    parts = 1 << np.arange(n)
    part = rng.choice(parts[parts & rec[1][0] > 0])
    z, k, risk = weighted(rec, part)
    key = h, rng.choice(k, p=g.norm(risk))
    j = rng.choice(8, p=g.law(x[None])[0])
    return z, g.r.small(rec) if plain else 0, c.simulator(rec, key, j)


def panel(rng, n, plain=False, size=128):
    x = rng.integers(2, size=(size, 3))
    z, u, key = zip(*(sample(rng, n, t, plain) for t in x), strict=True)

    def scale(a):
        v = np.stack(a)
        return v / v.sum((3, 4), keepdims=True)

    read, label = map(np.array, zip(*key, strict=True))
    return (x, scale(z), scale(u) if plain else None), (read, label)


def score(rng, n, models):
    (x, z, unweighted), key = panel(rng, n, True)
    arms = {k: p[x @ g.CODES] for k, p in models.items()}
    arms["truth"] = g.law(x)
    out = g.evaluate(z, key, arms)
    control = g.evaluate(
        unweighted, key, {"flat": arms["flat"], "blind": arms["triple"]}
    )["blind"]
    ix = g.action(g.table(arms["flat"], z))
    read, label = key
    row = np.arange(len(x))
    t = g.table(arms["triple"], unweighted)
    old = g.decide(t[:, 0].sum(1))
    control["common"] = g.mark(g.norm(t[row, ix, c.READ[read, ix]]), label, old)
    out["blind"] = control
    return out


def trial(seed):
    rng = np.random.default_rng(seed)
    models = g.baselines(*g.archive(rng, 1024))
    return [score(rng, n, models) for n in SIZES]


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
