"""Infer the validity of a check using old pairs without observing reset or expiry labels."""

import json

import numpy as np
import rtm_repair_memodaydory_stonebranchjay as h
from rtm_repair_memodaydory_mistfordfinch import a, g, r
from rtm_repair_memodaydory_stonebranchjay import b

SEEDS = range(163301001, 163301005)


def marginal(rho, n):
    return np.array([1 - rho + rho / (n - 1)] + [rho / (n - 1)] * (n - 2))


def chance(pi, n):
    v = np.array([marginal(rate, n) for rate in (pi[1].sum(), pi[:, 1].sum())])
    return (v * v).sum() / 2


def queries(t, rng, lam, past=False):
    idx = np.arange(2 * t.n)
    fresh = h.Link(t, rng, 0.0, 0.0)
    stale = h.Link(t, rng, 0.0, 0.0, True)
    stay = np.repeat(rng.random(t.n) < lam, 2)
    res = np.empty(len(idx), int)
    res[stay] = fresh.ask(idx[stay])
    res[~stay] = stale.ask(idx[~stay])
    if past:
        other = fresh.ask(idx)
        assert fresh.calls + stale.calls == len(idx) * 2
        return res, other
    assert fresh.calls + stale.calls == len(idx)
    return res


def calibrate(seed, size, lam, pi):
    rng = np.random.default_rng(seed + 40000)
    t = b.Episode(rng, 512, size, r.POS)
    t.observe()
    x, y = queries(t, rng, lam, True)
    s = chance(pi, size)
    return float(np.clip(((x == y).mean() - s) / (1 - s), 0.0, 1.0))


def normalize(raw):
    den = raw.sum((1, 2), keepdims=True)
    return raw / np.where(den > 0, den, 1.0)


def predict(t, model, table, pi, res):
    v, p, _, u = b.features(t, model)
    old, new = b.channels(t.x, t.inv, model[2].kernel, v, p, u).transpose(1, 0, 2)
    same = (res == t.order[:, 1]).astype(float)
    anonymous = np.full_like(same, 1.0 / (t.size - 1))
    z = np.stack([same, anonymous], 1)
    mass = ((z[::2] @ pi) * z[1::2]).sum(1)
    stale = mass[:, None, None] * b.direct(np.stack([old, new], 1), pi)
    val = table[res, t.x.left, t.x.right]
    raw = val[:, 0] * p[:, None] + val[:, 1] * (1 - p[:, None])
    gen = np.arange(t.size) == g.general(t.x)[:, None]
    known = u[:, None] * raw + (1 - u[:, None]) * raw.sum(1, keepdims=True) * gen
    fresh = b.direct(np.stack([old * same[:, None], known * anonymous[:, None]], 1), pi)
    return fresh, stale


def trial(seed, k, model, tables, n=2048):
    size = (6, 8)[k % 2]
    table, err = tables[size]
    train = (1.0, 0.5, 0.0, 1.0)[k // 2]
    actual = train if k < 6 else 0.0
    pi = r.fit(seed, size, r.POS, model[2].kernel)["memory"]
    rate = calibrate(seed, size, train, pi)
    rng = np.random.default_rng(seed)
    t = b.Episode(rng, n, size, r.POS)
    t.observe()
    res = queries(t, rng, actual)
    fresh, stale = predict(t, model, table, pi, res)
    impossible = fresh.sum((1, 2)) == 0
    fresh[impossible] = stale[impossible]
    pred = {
        tag: b.answer(w * fresh + (1 - w) * stale)
        for tag, w in {
            "memory": rate,
            "trust": 1.0,
            "skip": 0.0,
            "flat": 0.5,
            "ideal": actual,
        }.items()
    }
    pred["output"] = b.answer(rate * normalize(fresh) + (1 - rate) * normalize(stale))
    return t.evaluate(
        pred,
        error=err,
        params=rate,
        tied=int(impossible.sum()),
        conflict=int((pred["memory"] != pred["skip"]).sum()),
        changed=int((pred["memory"] != pred["trust"]).sum()),
    )


def batch(seed):
    model = b.fit(seed)
    tables = {n: h.triples(model[2].kernel, n) for n in (6, 8)}
    return [0, [trial(seed + 100 * k, k, model, tables) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
