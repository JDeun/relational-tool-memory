"""Spend each probe once, possibly after the first prediction."""

import json
from copy import copy

import numpy as np
from rtm_repair_memodaydory_sunrisepineauk import a, d, f, g, h, later, m, s, t

SEEDS = range(186101001, 186101005)


def fixed(mask, response, seed, k):
    return {"memory": response}, []


def trial(seed, k, trained, n=256, channel=fixed):
    R, law = d.graph(seed, k, (0.10, 0.50, 0.90, 1.0)[k // 2])
    task = d.job(seed, k, n)
    st = s.start(task, trained)
    w, u, _p, _rows, q = st
    full = np.where(t.active(u, task.size), q, 3)
    safe = f.certificate(u, R)
    # One simulator, distinct report and diagnostic interfaces.
    probe = copy(task)
    ctx, v, r = s.finish(task, trained, st, np.where(safe, 3, q))
    pred, err = h.evaluate(ctx, v, r, trained, R)
    early = ctx[1]
    # Do not reveal demand, the other table, or any late reply until now.
    req = np.repeat(np.random.default_rng(seed + 8000).random(n) < 0.5, 2)
    S, law2 = d.graph(seed + 12000, k)
    late = np.where(req & safe & ~f.certificate(u, S), full, 3)
    take = late < 3
    assert not (take & (early < 3)).any()
    reply = probe.ask(late) if take.any() else np.zeros_like(ctx[2])
    received, stats = channel(take, reply, seed, k)
    final = np.minimum(early, late)
    follow = {"omitted": later(v, ctx, r, trained, S, req)}
    info = {
        "route": a.a.counts(early),
        "timing": [
            int((full < 3).sum()),
            int((early < 3).sum()),
            int(take.sum()),
            int((final < 3).sum()),
        ],
        "ask": [int(req.sum() // 2)],
    }
    if stats:
        info["link"] = stats
    merged = {}
    for key, obs in received.items():
        alt = w, final, np.where(take, obs, ctx[2]), ctx[3], ctx[4]
        weights = t.state(alt, trained)
        merged[key] = weights
        follow[key] = later(v, alt, weights, trained, S, req)
    peer = d.job(seed, k, n)
    ctrl, view, wr = s.finish(peer, trained, s.start(peer, trained), q)
    np.testing.assert_array_equal(full, ctrl[1])
    paths = h.project(view, trained[1][2], R)
    pred["full"] = g.vote(a.c.mix(paths, wr))
    fixedpost = g.vote(a.c.mix(paths, t.state(ctrl, trained, t.edit(ctrl[0]))))
    info["early"] = m.compare(
        pred["memory"], pred["after"], r, (pred["full"], fixedpost, wr)
    )
    assert info["early"][:3] == [0, 0, 0]
    follow["full"] = later(view, ctrl, wr, trained, S, req)

    def rate(r):
        return r[0] / (r[0] + r[1])

    info["different"] = [
        int(((abs(rate(wt) - rate(wr)) > 1e-12) & req).sum()) for wt in merged.values()
    ]
    if channel is fixed:
        np.testing.assert_array_equal(reply[take], ctrl[2][take])
        for z, b in zip(follow["memory"], follow["full"]):
            np.testing.assert_array_equal(z, b)
    y = h.target(task, seed + 12000, law2)[req]
    for key, (ans, post) in follow.items():
        orig, corrected = follow["full"]
        ok = (y == ans).reshape(-1, 2)
        info["later_" + key] = [
            int((orig != ans).sum()),
            int((corrected != post).sum()),
            int(ok[:, 0].sum()),
            int(ok[:, 1].sum()),
            int(ok.all(1).sum()),
        ]
    return h.report(task, seed, law, pred, err, info)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
