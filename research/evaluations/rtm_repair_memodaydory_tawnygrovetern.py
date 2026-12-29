"""Preserve decisions when the public penalty can subsequently be withdrawn."""

import json

import numpy as np
import rtm_repair_memodaydory_sunfieldtern as c
from rtm_repair_memodaydory_sunfieldtern import a, b, t

SEEDS = range(181901001, 181901005)


def verify(r, terms, z, u):
    safe = np.ones(len(u), bool)
    stable = safe.copy()
    for x, y, public in terms:
        lo = r[:, :, :, None] * x + (1 - r[:, :, :, None]) * y
        L, valid = b.test(lo)
        hi = lo.copy()
        j = np.arange(len(u))
        hi[:, :, j, public] += z * (1 - u) * lo.sum(-1)
        H, known = b.test(hi)
        complete = valid & known & (L == H)
        safe &= complete[:, :2].all((0, 1))
        stable &= complete[:, 2].all(0) & (L == L[:, 2:3]).all((0, 1))
    return b.combine(safe, stable)


def terms(u, log, model):
    for j, (x, y) in enumerate(b.cases(u, log, model, 0)):
        yield x, y, 2 + (j // 5) * (j % 5 - 2)


def gate(z):
    def choose(w, u, log, model, coef):
        q = t.full(w, u, log, model, coef)
        r = c.states(w, coef, q, t.active(u, log[2]))
        skip = verify(r, terms(u, log, model), z, u)
        return np.where(skip, 3, q)

    return choose


def trial(seed, k, trained, z, n=2048):
    cases = [
        t.event(seed, k, n, trained, rule) for rule in (gate(z), t.full, c.gate(z))
    ]
    ctx = cases[0][0]
    counts = []
    for h in (0, z / 2, z):
        rows, base, fixed = [t.history(q, v, trained, h) for q, v in cases]
        counts.extend(t.changes(fixed, base)[:2])
        assert t.changes(rows, base)[:2] == [0, 0]
    pred, err = a.controls(ctx, trained, z, rows[0][0])
    pred.update(
        always=base[0][0], after=rows[1][0], refedit=base[1][0], fixed=fixed[0][0]
    )
    info = {
        "route": a.a.counts(ctx[1]),
        "original": a.a.counts(cases[1][0][1]),
        "drift": t.changes(rows, base),
        "single": a.a.counts(cases[2][0][1]) + t.changes(fixed, base),
        "reweight": counts,
    }
    return a.c.report(ctx[3], pred, err, info)


def batch(seed):
    trained = a.c.fit(seed)
    params = t.fit(seed, trained)
    return [params, [trial(seed + 100 * k, k, trained, params[1]) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
