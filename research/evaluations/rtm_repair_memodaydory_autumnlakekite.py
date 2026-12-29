"""Require a certificate for every possible future destination table."""

import json

import numpy as np
from rtm_repair_memodaydory_sunrisepineauk import (
    a,
    d,
    f,
    fit,
    g,
    gate,
    h,
    later,
    m,
    s,
    t,
)

SEEDS = range(185901001, 185901005)


def plan(seed, st, params, R, S):
    q = st[-1]
    single = f.certificate(st[1], R)
    both = single & f.certificate(st[1], S)
    select = gate.locate(seed, st, params[0])
    return {
        "full": q,
        "memory": np.where(both, 3, q),
        "publicgate": np.where(single, 3, q),
        "preview": np.where(single, 3, select),
        "bothgate": np.where(both, 3, select),
    }


def trial(seed, k, trained, params, n=256, planner=plan):
    R, law = d.graph(seed, k, (0.10, 0.50, 0.90, 1.0)[k // 2])
    pred, info = {}, {}
    err = 0.0
    task = d.job(seed, k, n)
    st = s.start(task, trained)
    S, law2 = d.graph(seed + 12000, k)
    choices = planner(seed, st, params, R, S)
    requested = np.repeat(np.random.default_rng(seed + 8000).random(n) < 0.5, 2)
    follow = {}
    for key, loc in choices.items():
        peer = task if key == "memory" else d.job(seed, k, n)
        init = st if key == "memory" else s.start(peer, trained)
        ctx, v, r = s.finish(peer, trained, init, loc)
        if key == "memory":
            base, err = h.evaluate(ctx, v, r, trained, R)
            pred.update(base)
            ans, post = base["memory"], base["after"]
            info["route"] = a.a.counts(ctx[1])
        else:
            paths = h.project(v, trained[1][2], R)
            ans = g.vote(a.c.mix(paths, r))
            post = g.vote(a.c.mix(paths, t.state(ctx, trained, t.edit(ctx[0]))))
            pred[key] = ans
        follow[key] = later(v, ctx, r, trained, S, requested)
        if key == "full":
            ref = ans, post, r
        info["decision_" + key] = a.a.counts(ctx[1]) + m.compare(ans, post, r, ref)
    asked = int(requested.sum() // 2)
    info["ask"] = [asked]
    y = h.target(task, seed + 12000, law2)[requested]
    for key, (ini, edit) in follow.items():
        ok = (ini == y).reshape(-1, 2)
        full, after = follow["full"]
        info["later_" + key] = [
            int((ini != full).sum()),
            int((edit != after).sum()),
            int(ok[:, 0].sum()),
            int(ok[:, 1].sum()),
            int(ok.all(1).sum()),
        ]
    assert info["decision_publicgate"][4:7] == [0, 0, 0]
    assert info["decision_memory"][4:7] == [0, 0, 0]
    assert info["later_memory"][:2] == [0, 0]
    return h.report(task, seed, law, pred, err, info)


def batch(seed):
    trained = a.c.fit(seed)
    params = fit(seed, trained)
    return [
        list(d.WIDTH),
        [trial(seed + 100 * k, k, trained, params) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
