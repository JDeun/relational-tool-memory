"""Use learned type probabilities to avoid unnecessary successor operations."""

import json

import numpy as np
import rtm_repair_memodaydory_rowanfieldwren as e
from rtm_repair_memodaydory_rowanfieldwren import a, b, c, g, guard, t

SEEDS = range(171301001, 171301005)
SIZES = (6, 8, 10, 12)


def job(seed, k, n):
    return e.Cycle(seed, k, n, step=1, size=SIZES[k // 2])


def observe(sample, kind, omit=False):
    w = sample.observe()
    u = e.types(sample._episode, kind)
    active = 1 - 2 * u <= 2 * sample.size * b.d.TOL
    act = np.where(active & (not omit), e.h.choose(sample.seed, sample.n), 3)
    reply = sample.ask(act)
    return w, u, active, act, reply, sample.reveal()


def decide(pub, base, raw):
    return np.where((base != pub) & (raw != pub), raw, base)


def resolve(x, model, u, idx, parts, r):
    out = g.general(x.x).copy()
    if not len(idx):
        return out, 0
    rows = c.mix(parts, [v[idx] for v in r])
    active = np.zeros(len(u), bool)
    active[idx] = True
    both = active[idx ^ 1]
    if both.any():
        out[idx[both]] = t.vote(rows[both])
    if both.all():
        return out, 0
    solo = idx[~both]
    p = b.d.norm(rows[~both])
    v = b.d.vote(p)
    lo = (p >= p.max(1, keepdims=True) - b.d.TOL / (1 - u[solo ^ 1, None])).argmax(1)
    if np.any(lo != v):
        return t.vote(c.mix(e.channels(x, model, 1), r)), 1
    out[solo] = v
    return out, 0


def trial(seed, k, trained, n=2048):
    coef, model = trained
    w, u, active, act, y, x = observe(job(seed, k, n), model[0])
    j = np.minimum(act, 2)
    idx = np.flatnonzero(active)
    parts = e.channels(x, model, 1, idx=idx)
    full = e.channels(x, model, 1)
    r, ref, err = c.validate(full, w, j, y, coef)
    rows = c.controls(w, j, y, coef)
    raw, n1 = resolve(x, model, u, idx, parts, r)
    base, n2 = resolve(x, model, u, idx, parts, rows["independent"])
    pub = g.general(x.x)
    wide = t.vote(c.mix(full, rows["independent"]))
    np.testing.assert_array_equal(base, wide)
    np.testing.assert_array_equal(raw, t.vote(ref))
    pred = {
        "memory": decide(pub, base, raw),
        "direct": decide(pub, wide, t.vote(ref)),
        "independent": base,
        "dynamic": raw,
        "protected": guard.guard(pub, base, raw),
    }
    for label in ("recent", "none", "erase", "reverse"):
        pred[label] = t.vote(c.mix(full, rows[label]))
    res = c.report(
        x,
        pred,
        err,
        {
            "route": a.counts(act),
            "work": [
                len(idx),
                int((active & ~active[np.arange(len(u)) ^ 1]).sum()),
                n1 + n2,
            ],
        },
    )
    assert sum(res["groups"]["independent"][0][2:]) == 0
    return res


def batch(seed):
    trained = c.fit(seed)
    return [0, [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
