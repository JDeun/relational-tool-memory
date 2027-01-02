"""Choose one intervention by summing over all future reports."""

import json

import numpy as np
import rtm_repair_memodaydory_embercoasttern as h
from rtm_repair_memodaydory_embercoasttern import a, g, s, t

SEEDS = range(184301001, 184301005)


def parts(u, p, gap, mode, op):
    n = len(u)
    return a.f.channels(
        a.f.View(None, np.full(n, gap), np.full(n, 2 + gap * mode), p, np.ones(n)), op
    )


def values(u, probs, rows, order, op, R):
    D, N = order.shape
    labels = order[:, (np.arange(N)[:, None] + a.f.DELTA) % N]
    branches = np.asarray(list(a.j.v.branches(rows)))
    val = np.zeros((3, D))
    for mode, p in enumerate(probs):
        for gap in range(-2, 3):
            tool = parts(u, p, gap, mode, op)
            out = sum(
                tool[:, :, i, None, None] * R[:, labels[:, :, i]] for i in range(5)
            )
            out *= u[:, None, None]
            out[
                :, np.arange(D)[:, None], np.arange(N), labels[:, :, 2 + gap * mode]
            ] += ((1 - u) * tool.sum(2))[:, :, None]
            for x, y in branches:
                for j in range(3):
                    val[j] += (
                        (x[j, :, None, None] * out[0] + y[j, :, None, None] * out[1])
                        .max(2)
                        .sum(1)
                    )
    return val / (4 * N)


def brute(u, probs, rows, order, op, R):
    val = np.zeros((3, len(u)))
    for mode, p in enumerate(probs):
        for gap in range(-2, 3):
            for i in range(order.shape[1]):
                v = a.f.View(
                    order[:, (i + a.f.DELTA) % order.shape[1]],
                    np.full(len(u), gap),
                    np.full(len(u), 2 + gap * mode),
                    p,
                    u,
                )
                full = h.project(v, op, R, True)
                for z in (-1, 1):
                    for loc in range(3):
                        wt = a.c.weights(rows, np.full(len(u), loc), np.full(len(u), z))
                        val[loc] += a.c.mix(full, wt).max(1)
    return val / (4 * order.shape[1])


def pick(v):
    return s.i.m.b.pick(v)


def run(seed, k, n, trained, task, state, R, law, plans, info):
    ctx, v, r = s.finish(task, trained, state, plans["memory"])
    pred, err = h.evaluate(ctx, v, r, trained, R)
    ref = ctx[1]
    info["route"] = a.a.counts(ref)
    for key, loc in plans.items():
        if key == "memory":
            continue
        peer = h.job(seed, k, n)
        ctx0, v0, r0 = s.finish(peer, trained, s.start(peer, trained), loc)
        np.testing.assert_array_equal(ref == 3, ctx0[1] == 3)
        pred[key] = g.vote(a.c.mix(h.project(v0, trained[1][2], R), r0))
        info[key] = a.a.counts(ctx0[1]) + [
            int((ref != ctx0[1]).sum()),
            int((pred[key] != pred["memory"]).sum()),
        ]
    return h.report(task, seed, law, pred, err, info)


def trial(seed, k, trained, n=256):
    R, law = h.graph(seed, k)
    task = h.job(seed, k, n)
    state = s.start(task, trained)
    _, u, p, rows, q = state
    order = task._episode.inv.argsort(1)
    op = trained[1][2]
    val = values(u, p, rows, order, op, R)
    loc = pick(val)
    m, P, Q = rows
    plans = {
        "memory": loc,
        "name": q,
        "weighted": pick(u * abs(Q - m * P)),
        "random": a.e.h.choose(seed, task.n),
        "rolled": pick(values(u, p, rows, order, op, np.roll(R, 1, axis=1))),
    }
    active = t.active(u, task.size)
    info = {
        "value": [
            float(val[j, np.arange(len(u))][active].sum()) for j in plans.values()
        ]
    }
    return run(seed, k, n, trained, task, state, R, law, plans, info)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(h.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
