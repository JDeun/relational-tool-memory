"""Robustly omit a probe before any single old-sign edit."""

import json

import numpy as np
import rtm_repair_memodaydory_stormcedarjay as b
from rtm_repair_memodaydory_stormcedarjay import a, t

SEEDS = range(180701001, 180701005)


def edits(w):
    yield w
    old = w.z.old
    for sign in (-1, 1):
        mask = old == sign
        row = mask.argmax(0)
        col = np.flatnonzero(mask.any(0))
        after = old.copy()
        after[row[col], col] *= -1
        yield w._replace(z=w.z._replace(old=after))


def states(w, coef, q, on, check=False):
    r = np.stack([b.rates(v, coef, q, on) for v in edits(w)])
    if check:
        for index in range(4):
            x = b.rates(t.edit(w, index), coef, q, on)
            assert np.all(np.min(abs(r - x).max(1), axis=0) < 2e-12)
    return r


def compute(r, terms):
    safe = np.ones(r.shape[-1], bool)
    stable = safe.copy()
    same = safe.copy()
    for x, y in terms:
        raw = r[:, :, :, None] * x + (1 - r[:, :, :, None]) * y
        top, ok = b.test(raw)
        safe &= ok[:, :2].all((0, 1))
        stable &= ok[:, 2].all(0) & (top == top[:, 2:3]).all((0, 1))
        same &= (top == top[0, 0]).all((0, 1))
    skip = b.combine(safe, stable)
    return skip, skip & same


def gate(z, counts=None):
    def choose(w, u, log, model, coef):
        q = t.full(w, u, log, model, coef)
        on = t.active(u, log[2])
        r = states(w, coef, q, on, counts is not None)
        skip, same = compute(r, b.cases(u, log, model, z))
        if counts is not None:
            exact = np.max(np.abs(r - r[:, 2:3]), axis=(0, 1)) <= 1e-12
            counts.extend(
                [int((on & mask).sum()) for mask in (skip, same, skip & exact)]
            )
        return np.where(skip, 3, q)

    return choose


def trial(seed, k, trained, z, n=2048):
    counts = []
    row = t.trial(
        seed,
        k,
        trained,
        z,
        n,
        lambda h: gate(h, counts),
        {"now": b.gate(z), "gain": t.gate(z)},
    )
    info = row["info"]
    info["safe"] = counts
    assert info["drift"][:2] == [0, 0]
    assert counts[0] == info["route"][3] - info["original"][3]
    return row


def batch(seed):
    trained = a.c.fit(seed)
    params = t.fit(seed, trained)
    return [params, [trial(seed + 100 * k, k, trained, params[1]) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
