"""A frozen challenger, evaluated once on independent, one-action validation logs."""

import json

import numpy as np
import rtm_repair_memodaydory_honeyrail as d

c, w = d.c, d.w
SEEDS = range(68701001, 68701013)


def shifted(rng, n, mode):
    o, z = w.panel(rng, 3, n)
    seq = o.events.copy()
    u, v, _ = w.flags(o)
    if mode == 1:
        seq[:, :, 2] ^= 1
    if mode == 2:
        seq[:, :, 2] = rng.integers(2, size=(n, 2))
    if mode == 3:
        seq[:, :, 2] ^= (u != v)[:, None]
    return o._replace(events=seq), z


def solve(o, key):
    return c.ridge(d.design(o), np.eye(4)[key], 32)


def hide(o):
    rows = []
    for a, b in c.BITS:
        seq = o.events.copy()
        seq[:, :, 2] = (a, b)
        rows.append(d.design(o._replace(events=seq)))
    return np.mean(rows, axis=0)


def prepare(m, o, b, blank=False):
    (old, freq, _), link = m
    x = d.design(o)
    l = d.links(o, link)
    policies = {}
    for k, prior in [("old", x @ old), ("new", x @ b)] + (
        [("hide", hide(o) @ old)] if blank else []
    ):
        j = c.norm(prior)[:, None, None, :] * freq[d.strata(o)]
        policies[k] = (d.choose(d.quality(j, l)), j)
    return policies, l


def contributions(plans, l, rec, truth):
    a, pr, y = rec

    def observed(name):
        which, j = plans[name]
        pred = d.predict(j, l, a, y)[0][:, 2]
        return ((which == a) & (pred == truth)).astype(float) / pr

    old = plans["old"][0]
    pi = np.where(old == a, pr, 1 - pr)
    return pi * (observed("new") - observed("old"))


def threshold(v):
    assert np.min(v) >= -1.0 - 1.0e-12
    trace = np.cumsum(np.log1p(0.5 * v))
    idx = np.flatnonzero(trace >= np.log(20.0))
    return int(idx[0] + 1) if len(idx) else 0


def compare(m, b, o, z):
    plans, l = prepare(m, o, b, True)
    pred = {}
    for k, (a, j) in plans.items():
        y = w.probe(o, z, a)
        pred[k] = d.predict(j, l, a, y)[0][:, 2]
    key = w.fire(o, z) @ np.array([2, 1])
    return {k: int((answer == key).sum()) for k, answer in pred.items()}


def group(rng, m, mode):
    o, z = shifted(rng, 256, mode)
    b = solve(o, z.change @ np.array([2, 1]))
    v, t = shifted(rng, 512, mode)
    p, l = prepare(m, v, b)
    coin = rng.random(512)
    when = []
    for e in (0.5, 0.1):
        log = w.log(v, t, coin, e)
        score = contributions(p, l, log, w.fire(v, t) @ np.array([2, 1]))
        when.append(threshold(score))
    hits = compare(m, b, *shifted(rng, 256, mode))
    return {
        "when": when,
        "hits": hits,
        "selected": [hits["new" if k else "old"] for k in when],
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    m = d.train(rng)
    return [group(rng, m, i) for i in range(4)]


def study(seeds=SEEDS):
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
