"""Verify delayed responses on a second query for every pair."""

import json
from copy import copy

import numpy as np
import rtm_repair_memodaydory_willowduskchat as link
from rtm_repair_memodaydory_redhillmagpie import a, d, f, g, h, s, t

SEEDS = range(186501001, 186501005)


def trial(seed, k, trained, n=256):
    R, _ = d.graph(seed, k, (0.10, 0.50, 0.90, 1.0)[k // 2])
    task = d.job(seed, k, n)
    st = s.start(task, trained)
    w, u, _, _, q = st
    safe = f.certificate(u, R)
    probe = copy(task)
    ctx, v, r = s.finish(task, trained, st, np.where(safe, 3, q))
    first = g.vote(a.c.mix(h.project(v, trained[1][2], R), r))
    S, law = d.graph(seed + 12000, k)
    take = safe & t.active(u, task.size) & ~f.certificate(u, S)
    assert not (take & (ctx[1] < 3)).any()
    late = np.where(take, q, 3)
    obs = probe.ask(late) if take.any() else np.zeros_like(u)
    received, linkstats = link.link(take, obs, seed, k)
    act = np.minimum(late, ctx[1])
    paths = h.project(v, trained[1][2], S)
    pred = {}
    for name, signal in received.items():
        state = w, act, np.where(take, signal, ctx[2]), ctx[3], ctx[4]
        wt = t.state(state, trained)
        if name == "memory":
            pred, err = h.evaluate(state, v, wt, trained, S)
        else:
            pred[name] = g.vote(a.c.mix(paths, wt))
    np.testing.assert_array_equal(pred["expanded"], pred["memory"])
    pred["omitted"] = g.vote(a.c.mix(paths, r))
    peer = d.job(seed, k, n)
    ctrl, view, wr = s.finish(peer, trained, s.start(peer, trained), q)
    np.testing.assert_array_equal(
        first, g.vote(a.c.mix(h.project(view, trained[1][2], R), wr))
    )
    pred["full"] = g.vote(a.c.mix(h.project(view, trained[1][2], S), wr))
    info = {
        "route": a.a.counts(act),
        "link": linkstats,
        "timing": [
            int((ctrl[1] < 3).sum()),
            int((ctx[1] < 3).sum()),
            int(take.sum()),
            int((act < 3).sum()),
        ],
    }
    return h.report(task, seed + 12000, law, pred, err, info)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
