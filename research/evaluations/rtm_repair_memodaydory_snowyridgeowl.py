"""Preserve public answers selected by local regression before accepting a paired update."""

import json
from copy import copy

import numpy as np
from rtm_repair_memodaydory_whitegrovelark import (
    a,
    compose,
    d,
    evaluate,
    f,
    g,
    h,
    noise,
    paired,
    s,
    t,
)

SEEDS = range(189101001, 189101005)


def protect(public, base, next_answer):
    return np.where(base == public, base, next_answer)


def trial(
    seed,
    k,
    trained,
    n=256,
):
    (bias, slope, mean), local = paired(seed, k, trained)
    R, _ = d.graph(seed, k, (0.35, 0.65, 0.84, 0.96)[k // 2])
    task = d.job(seed, k, n)
    st = s.start(task, trained)
    w, u, _, _, q = st
    safe = f.certificate(u, R)
    probe = copy(task)
    ctx, v, r = s.finish(task, trained, st, np.where(safe, 3, q))
    first = g.vote(a.c.mix(h.project(v, trained[1][2], R), r))
    S, law = d.graph(seed + 12000, k, 0.16)
    take = safe & t.active(u, task.size) & ~f.certificate(u, S)
    assert not (take & (ctx[1] < 3)).any()
    late = np.where(take, q, 3)
    obs = probe.ask(late) if take.any() else np.zeros_like(u)
    y = np.where(take, obs * noise(task, seed + 22000), ctx[2])
    act = np.minimum(late, ctx[1])
    coef = compose(trained[0], take, bias, slope)
    pred, err = evaluate(w, act, y, v, trained, S, coef)
    paths = h.project(v, trained[1][2], S)
    localcoef = compose(trained[0], take, *local[:2])
    base, err2 = evaluate(w, act, y, v, trained, S, localcoef)
    err = max(err, err2)
    pred["local"] = base["memory"]
    pred["free"] = pred["memory"]
    pub = g.public(v)
    for key in ("memory", "direct", "output", "after"):
        pred[key] = protect(pub, base[key], pred[key])
    np.testing.assert_array_equal(pred["memory"], pred["direct"])
    np.testing.assert_array_equal(pred["memory"], pred["output"])
    for rec, key in (
        (w, "memory"),
        (t.edit(w), "after"),
        (w, "memory"),
        (t.edit(w), "after"),
    ):

        def choose(param, rec=rec):
            weights = a.c.weights(
                a.h.channel(rec, param, "memory"), np.minimum(act, 2), y
            )
            return g.vote(a.c.mix(paths, weights))

        np.testing.assert_array_equal(
            pred[key], protect(pub, choose(localcoef), choose(coef))
        )
    for name, val in {
        "plug": bias + slope * w.d,
        "constant": mean,
        "unscaled": 1,
    }.items():
        wt = a.c.weights(st[3], np.minimum(act, 2), np.where(take, val * y, y))
        pred[name] = g.vote(a.c.mix(paths, wt))
    pred["omitted"] = g.vote(a.c.mix(paths, r))
    peer = d.job(seed, k, n)
    ctrl, view, wr = s.finish(peer, trained, s.start(peer, trained), q)
    np.testing.assert_array_equal(
        first, g.vote(a.c.mix(h.project(view, trained[1][2], R), wr))
    )
    pred["full"] = g.vote(a.c.mix(h.project(view, trained[1][2], S), wr))
    info = {
        "route": a.a.counts(act),
        "weight": [bias, slope, mean, *local],
        "timing": [
            int((ctrl[1] < 3).sum()),
            int((ctx[1] < 3).sum()),
            int(take.sum()),
            int((act < 3).sum()),
        ],
    }
    res = h.report(task, seed + 12000, law, pred, err, info)
    assert res["groups"]["local"][0][3] == 0
    return res


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
