"""Six interventions and two withheld decisions under competing reasons for a mismatch."""

import json
from functools import cache

import numpy as np

SEEDS = range(61401001, 61401009)
AB = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
LIFE = np.column_stack([np.repeat(AB, 2, 0), np.arange(8) % 2])
READ = (np.arange(64)[:, None] >> np.array([4, 5, 0, 1, 2, 3])) & 1
BITS = (np.arange(4)[:, None] >> np.arange(2)) & 1


@cache
def rules(n):
    return np.array([i for i in range(1 << n) if i.bit_count() in (2, 3)])


def apply(m, x):
    return ((m & x) == m).astype(int)


def wire(rng, n):
    full = (1 << n) - 1
    a, i, j = rng.choice(n, 3, replace=False)
    x = full ^ (1 << a)
    ask = full ^ (1 << np.array([i, j]))
    pool = np.setdiff1d(np.arange(1 << n), np.r_[x, ask])
    pick = rng.choice(pool, 8, replace=False)
    old = np.r_[x, pick[:4]]
    keys = rules(n)
    h, k = rng.choice(keys), rng.choice(keys[(x & keys) == keys])
    return (n, old, apply(h, old), pick[4:], ask), (h, k)


def simulator(record, hidden, life):
    a, b, f = LIFE[life]
    h, k = hidden
    _, _, _, probes, ask = record
    probe = apply(h, probes) ^ (b * apply(k, probes))
    ans = apply(h, ask) ^ (np.array([b, f]) * apply(k, ask))
    return int(16 * a + 32 * b + probe @ (1 << np.arange(4))), int(ans @ [1, 2])


def candidates(record):
    n, old, y, _, _ = record
    keys = rules(n)
    h = keys[(apply(keys[:, None], old) == y).all(1)]
    k = keys[(keys & old[0]) == keys]
    return h, k


def signatures(keys, targets):
    x = apply(keys[:, None], targets)
    return np.unique(x @ (1 << np.arange(6)), return_counts=True)


def fold(record):
    h, k = candidates(record)
    targets = np.r_[record[4], record[3]]
    x, r = signatures(h, targets)
    y, s = signatures(k, targets)
    mask = LIFE[:, 1] * 61 + LIFE[:, 2] * 2
    code = x[None, :, None] ^ (mask[:, None, None] & y[None, None, :])
    w = np.zeros((8, 256), dtype=np.int64)
    off = (LIFE[:, 0] * 64 + LIFE[:, 1] * 128)[:, None, None]
    np.add.at(w, (np.arange(8)[:, None, None], code + off), r[:, None] * s)
    return w.reshape(8, 64, 4)


def full(record):
    h, k = candidates(record)
    w = np.zeros((8, 64, 4), np.int64)
    _, _, _, probes, ask = record

    def sig(m):
        return np.r_[apply(m, probes), apply(m, ask)]

    for a, b in [(a, b) for a in h for b in k]:
        x = sig(a) ^ (LIFE[:, [1, 1, 1, 1, 1, 2]] * sig(b))
        z = x[:, :4] @ (1 << np.arange(4)) + LIFE[:, :2] @ [16, 32]
        w[np.arange(8), z, x[:, 4:] @ [1, 2]] += 1
    return w


def determined(w):
    def fixed(u):
        yes = u @ BITS
        return np.r_[(yes == 0) | (yes == u.sum()), (u > 0).sum() == 1]

    r = w.sum(0)
    base = fixed(r.sum(0))
    arms = [
        np.logical_and.reduce(
            [fixed(r[col == t].sum(0)) for t in (0, 1) if r[col == t].sum()]
        )
        for col in READ.T
    ]
    return np.stack([base, *arms]).astype(int)


def case(rng, n):
    record, key = wire(rng, n)
    w = fold(record)
    assert np.array_equal(w, full(record))
    for j in range(8):
        r, a = simulator(record, key, j)
        assert w[j, r, a] > 0
    return determined(w)


def study(seeds=SEEDS):
    def trial(rng):
        return [sum(case(rng, n) for _ in range(4)).tolist() for n in range(5, 9)]

    return [trial(np.random.default_rng(seed)) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
