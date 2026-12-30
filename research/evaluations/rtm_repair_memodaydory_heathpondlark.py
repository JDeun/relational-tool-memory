"""Certify an action using independent mean and endpoint mixtures for each channel."""

import json

import numpy as np
import rtm_repair_memodaydory_cedarvaleswift as c
from rtm_repair_memodaydory_cedarvaleswift import GRID, a, f, h, u, x, y

SEEDS = range(260701001, 260701005)
ARMS = (*h.BASE, "full", "lag", "short", "three")


def support(error, weight):
    atoms, inv = np.unique(error, return_inverse=True)
    w = np.bincount(inv.ravel(), np.asarray(weight).ravel())
    use = w > 0
    p = atoms[use]
    channel = np.eye(2)[None] * (1 - 2 * p[:, None, None]) + p[:, None, None]
    assert np.all(w >= 0) and abs(w.sum() - 1) < 1e-12
    return channel, w[use]


def bounds(channels, k=4):
    errors = np.sort(np.minimum(channels[:, 0, 0], channels[:, 1, 0]))
    assert np.allclose(channels[:, 0, 0], channels[:, 1, 1], atol=1e-13, rtol=0.0)
    arr = errors.reshape(k, -1)
    means = arr.mean(1)
    lo, hi = arr[:, 0], arr[:, -1]
    ratio = np.divide(means - lo, hi - lo, where=hi > lo, out=np.zeros(k))
    ratio = np.clip(ratio, 0.0, 1.0)
    return (
        support(means, np.ones(k) / k),
        support(np.r_[lo, hi], np.r_[1 - ratio, ratio] / k),
        support(errors, np.ones(len(errors)) / len(errors)),
    )


def weighted(base, top, curve, atoms):
    bank, weight = atoms
    n = len(bank)
    ch = bank.reshape(-1, 2)
    v2 = ch @ base
    weight2 = v2.sum(-1)
    now = weight2 * np.interp(v2[..., 1] / weight2, GRID, curve)
    both = v2 @ ch.T
    last = (ch @ top) @ ch.T
    value = both[:, :, None] * np.interp(last / both[:, :, None], GRID, curve)
    future = value.reshape(4, 2, 2, 2 * n, n, 2).sum(-1).max(2) @ weight
    return (now + future).reshape(4, 2, n, 2).sum(-1).max(1) @ weight


def fit(seed):
    counts, data, widths = x.fit(seed)
    return counts, {k: (v, bounds(v[2])) for k, v in data.items()}, widths


def decide(st, signs, cfg, tabs, bits, pool, method):
    pack, atoms = cfg
    note = {
        "live": 0,
        "pruned": 0,
        "total": 0,
        "spent": 0,
        "wrong": 0,
        "loss": 0,
        "span": 0,
    }
    if method in ("three", "short") or len(signs) >= 21:
        return y.choose(
            st,
            signs,
            pack,
            tabs,
            bits,
            pool,
            "memory" if method == "analytic" else method,
        )[0], note
    curve = pack[0]
    ch = tabs[0].sum(2)
    mass = ch @ u.mode(st)
    states = y.first(st, signs, ch, method == "lag")
    base, top = (c.direct if method == "full" else c.triple)(states, signs)
    v1 = np.interp(states[..., 1].sum((1, 2, 3)), GRID, curve)

    def calc(i):
        return ((v1 + weighted(base, top, curve, atoms[i])).reshape(2, 2) @ mass)[
            list(bits[:2])
        ]

    if method != "memory":
        return f.rank(calc(0 if method == "analytic" else 2)), note
    lo, hi = calc(0), calc(1)
    j = f.rank(lo)
    stop = bool(lo[j] > hi[1 - j] + 1e-10)
    exact = calc(2)
    idx = j if stop else f.rank(exact)
    assert (
        idx == f.rank(exact)
        and np.all(lo <= exact + 1e-11)
        and np.all(hi >= exact - 1e-11)
    )
    low, high, total = [len(v[1]) ** 2 for v in atoms]
    note.update(
        live=1,
        pruned=int(stop),
        total=total,
        spent=low + high + (0 if stop else total),
        wrong=int(idx != j),
        loss=round(1e9 * (exact.max() - exact[j])),
        span=round(1e9 * (hi - lo).sum()),
    )
    return idx, note


def batch(seed):
    params = fit(seed)
    return [x.compare(seed, k, *params, ARMS, decide, "full") for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
