"""Reuse both source posteriors and the joint evidence in the following block."""

import json

import numpy as np
import rtm_repair_memodaydory_baywoodwren as d
from rtm_repair_memodaydory_baywoodwren import a, i, t

SEEDS = range(182301001, 182301005)
SIZES = (20, 36, 60, 84)


def job(seed, k, n):
    return a.f.job(seed, k, n, SIZES)


def start(task, trained):
    coef, model = trained
    w = task.observe()
    s = task._episode
    u = a.e.types(s, model[0])
    log = (s.inv, s.log, task.size)
    p = a.j.source(log, model[1])
    rows = a.h.channel(w, coef, "memory")
    q = i.m.b.pick(d.score(rows, u, p, model[2].kernel))
    return w, u, p, rows, q


def view(x, u, probs):
    raw = a.f.b.coordinates(x.inv, x.x)
    delta = a.f.gap(raw, x.size)
    p = np.where(raw.mode, probs[1], probs[0])
    labels = np.take_along_axis(x.order, (raw.left[:, None] + a.f.DELTA) % x.size, 1)
    return a.f.View(labels, delta, np.where(raw.mode, delta, 0) + 2, p, u)


def finish(task, trained, state, loc, baseline=False):
    w, u, p, rows, _ = state
    act = np.where(t.active(u, task.size), loc, 3)
    y = task.ask(act)
    x = task.reveal()
    v = a.f.view(x, trained[1], u) if baseline else view(x, u, p)
    if baseline:
        rows = a.h.channel(w, trained[0], "memory")
    r = a.c.weights(rows, np.minimum(act, 2), y)
    parts = a.f.channels(v, trained[1][2])
    return (w, act, y, x, parts), v, r


def event(seed, k, n, trained, policy=None):
    task = job(seed, k, n)
    state = start(task, trained)
    _w, u, _p, rows, q = state
    if policy == "random":
        q = a.e.h.choose(seed, task.n)
    elif policy == "neutral":
        tab = i.m.compile_table(trained[1][2])
        q = i.m.b.pick(i.m.score(rows, u, tab))
    elif callable(policy):
        q = policy(state, trained, task.size)
    return finish(task, trained, state, q, policy == "basic")


def sample(seed, trained, n, policy=None):
    for k in range(8):
        ctx, v, r = event(seed + 3000 + 100 * k, k, n, trained, policy)
        yield v, a.c.mix(ctx[4], r)


def fit(seed, trained, n=256):
    cap = 0.98 * a.risk(sample(seed, trained, n, "random"), 0)
    return [cap, *a.fit(list(sample(seed, trained, n)), cap)]


def trial(seed, k, trained, z, n=1024):
    ctx, v, r = event(seed, k, n, trained)
    out = a.vote(v, a.c.mix(ctx[4], r), z)
    pred, err = a.controls(ctx, trained, z, out)
    rows = t.history(ctx, v, trained, z)
    pred["after"] = rows[1][0]
    ref, vb, _ = event(seed, k, n, trained, "basic")
    diff = t.changes(rows, t.history(ref, vb, trained, z))
    assert diff == [0] * 4
    pred["basic"] = a.vote(vb, a.c.mix(ref[4], t.state(ref, trained)), z)
    err = max(err, float(abs(v.p - vb.p).max()), float(abs(ctx[4] - ref[4]).max()))
    info = {"route": a.a.counts(ctx[1]), "drift": diff}
    for policy in ["neutral", "random"]:
        other, vo, weights = event(seed, k, n, trained, policy)
        pred[policy] = a.vote(vo, a.c.mix(other[4], weights), z)
        info[policy] = a.a.counts(other[1])
    return a.c.report(ctx[3], pred, err, info)


def batch(seed):
    trained = a.c.fit(seed)
    params = fit(seed, trained)
    return [params, [trial(seed + 100 * k, k, trained, params[1]) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
