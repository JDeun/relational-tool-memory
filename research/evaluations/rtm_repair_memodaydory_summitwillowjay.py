"""Retain evidence when a later routing question could need it."""

import json

import numpy as np
import rtm_repair_memodaydory_dawnheathgull as g
from rtm_repair_memodaydory_dawnheathgull import a, c, s, t

SEEDS = range(182701001, 182701005)


def influence(rows, q):
    m, p, r = rows
    idx = q, np.arange(len(q))
    return 0.45 * abs(r[idx] - m * p[idx])


def danger(state, trained):
    w, _u, _p, _rows, q = state
    return np.maximum.reduce(
        [influence(a.h.channel(v, trained[0], "memory"), q) for v in c.edits(w)]
    )


def policies(seed, trained, state, size):
    _w, u, _p, rows, q = state
    all_omit = g.local(state, trained, size)
    ids = np.flatnonzero((all_omit == 3) & t.active(u, size))
    risk = danger(state, trained)
    random = np.random.default_rng(seed + 4000).random(len(u))
    choices = {"full": q, "local": all_omit}
    for key, score in {
        "memory": risk,
        "weighted": u * risk,
        "initial": influence(rows, q),
        "random": random,
    }.items():
        keep = q.copy()
        keep[ids[np.argsort(score[ids], kind="stable")[: len(ids) // 2]]] = 3
        choices[key] = keep
    return choices


def trial(seed, k, trained, n=512, choose=policies):
    R, law = g.graph(seed, k)
    task = s.job(seed, k, n)
    state = s.start(task, trained)
    plans = choose(seed, trained, state, task.size)
    ctx, v, r = s.finish(task, trained, state, plans["memory"])
    pred, err, after = g.evaluate(ctx, v, r, trained, R)
    pred["after"] = after
    orig = t.history(ctx, v, trained, 0)
    info = {"route": a.a.counts(ctx[1])}
    for key, loc in plans.items():
        if key == "memory":
            continue
        other, first, ans, post = g.compare(
            seed, k, n, trained, lambda *_, loc=loc: loc, R
        )
        assert t.changes(first, orig)[:2] == [0, 0]
        if key == "full":
            ref, amended = ans, post
        pred[key] = ans
        info[key] = a.a.counts(other[1]) + [
            int((ans != ref).sum()),
            int((post != amended).sum()),
        ]
        if key not in ("full", "local"):
            assert info[key][3] == info["route"][3]
    info["terminal"] = [
        int((pred["memory"] != ref).sum()),
        int((after != amended).sum()),
    ]
    return g.report(seed, ctx, law, pred, err, info)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(g.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
