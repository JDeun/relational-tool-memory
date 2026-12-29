"""Pass precomputed locations to the next layer for robust pairs."""

import json

import numpy as np
import rtm_repair_memodaydory_baywoodwren as d
import rtm_repair_memodaydory_sunfieldtern as c
from rtm_repair_memodaydory_sunfieldtern import a, b, t

SEEDS = range(181101001, 181101005)


def bound(r):
    return np.stack([r.min((0, 1)), r.max((0, 1))])


def bank(span, terms):
    ok = np.ones(span.shape[1], bool)
    labels = []
    for x, y in terms:
        raw = span[:, :, None] * x + (1 - span[:, :, None]) * y
        top, safe = b.test(raw)
        ok &= safe.all(0) & (top[0] == top[1])
        labels.append(top[0])
    return np.repeat(ok.reshape(-1, 2).all(1), 2), np.asarray(labels, dtype=np.uint8)


def plan(w, u, log, model, coef, z):
    loc = d.selector(w, u, log, model, coef)
    active = t.active(u, log[2])
    r = c.states(w, coef, loc, active)
    skip, lookup = bank(bound(r), b.cases(u, log, model, z))
    return np.where(skip, 3, loc), skip, lookup


def gate(z):
    def choose(w, u, log, model, coef):
        return plan(w, u, log, model, coef, z)[0]

    return choose


def lookup(table, mask, v, mode):
    j = np.flatnonzero(mask)
    pos = 5 * mode[j].astype(int) + v.gap[j] + 2
    return v.labels[j, table[pos, j]]


def trial(seed, k, trained, z, n=2048):
    saved = []

    def choose(w, u, log, model, coef):
        move, skip, table = plan(w, u, log, model, coef, z)
        saved.extend((skip, table))
        return move

    ctx, v = t.event(seed, k, n, trained, choose)
    skip, table = saved
    rows = t.history(ctx, v, trained, z)
    pred, err = a.controls(ctx, trained, z, rows[0][0])
    before, vb = t.event(seed, k, n, trained, t.full)
    ref = t.history(before, vb, trained, z)
    simple, vs = t.event(seed, k, n, trained, c.gate(z))
    reduced = t.history(simple, vs, trained, z)
    pred.update(
        always=ref[0][0], after=rows[1][0], refedit=ref[1][0], single=reduced[0][0]
    )
    chosen = lookup(table, skip, v, ctx[3].x.mode)
    for r, q in zip(rows, ref):
        np.testing.assert_array_equal(r[0], q[0])
        np.testing.assert_array_equal(r[0][skip], chosen)
    info = {
        "route": a.a.counts(ctx[1]),
        "original": a.a.counts(before[1]),
        "drift": t.changes(rows, ref),
        "single": a.a.counts(simple[1]) + t.changes(reduced, ref),
        "bank": [int(skip.sum()), table.nbytes],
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
