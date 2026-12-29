"""Lock the first response before demand and late delivery."""

import json
from copy import copy

import numpy as np
import rtm_repair_memodaydory_rainwoodlark as link
from rtm_repair_memodaydory_rainwoodlark import a, d, f, g, h, s, t

SEEDS = range(187501001, 187501005)


def table(seed, k):
    return d.graph(seed, k, (0.35, 0.65, 0.84, 0.96)[k // 2])


def demand(seed, n, rate):
    return np.repeat(np.random.default_rng(seed + 8000).random(n) < rate, 2)


def default(seed, k, trained):
    return link.learn(seed, k), None


def defer(state, safe, params, rate, fail, charge):
    return np.where(safe, 1, 2)


def plan(k):
    return (0.2, 0.8)[k % 2], (0.0, 0.25)[k // 4], 0.003


def trial(seed, k, trained, n=256, fit=default, decide=defer, scenario=plan):
    rate, fail, charge = scenario(k)
    est, params = fit(seed, k, trained)
    R, law = table(seed, k)
    task = d.job(seed, k, n)
    st = s.start(task, trained)
    w, u, _p, rows, q = st
    active = t.active(u, task.size)
    safe = f.certificate(u, R)
    probe = copy(task)
    action = decide(st, safe, params, rate, fail, charge)
    assert (action[~safe] == 2).all()
    ctx, v, r = s.finish(task, trained, st, np.where(action == 2, q, 3))
    first, err = h.evaluate(ctx, v, r, trained, R)
    frozen = first["memory"].copy()
    req = demand(seed, n, rate)
    S, law2 = d.graph(seed + 12000, k, 0.16)
    allowed = active & ~f.certificate(u, S)
    need = req & allowed & (action == 1)
    failed = need & (np.random.default_rng(seed + 9000).random(len(u)) < fail)
    use = need & ~failed
    assert not (need & (ctx[1] < 3)).any()
    late = np.where(need, q, 3)
    obs = probe.ask(late) if need.any() else np.zeros_like(u)
    y = np.where(use, obs * link.noise(task, seed + 22000), ctx[2])
    act = np.minimum(late, ctx[1])
    coef = link.compose(trained[0], use, *est[:2])
    pred, err2 = link.evaluate(w, act, y, v, trained, S, coef)
    np.testing.assert_array_equal(frozen, first["memory"])
    peer = d.job(seed, k, n)
    ctrl, view, wr = s.finish(peer, trained, s.start(peer, trained), q)
    paths = h.project(view, trained[1][2], S)
    pred["full"] = g.vote(a.c.mix(paths, wr))
    pred["unavailable"] = g.vote(a.c.mix(paths, r))
    pred["omitted"] = g.vote(
        a.c.mix(paths, a.c.weights(rows, q, np.where(safe, 0.0, ctrl[2])))
    )
    pred["defer"] = late_control(
        seed, trained, ctrl, paths, safe, safe & req & allowed, fail, est, peer
    )
    if decide is defer:
        np.testing.assert_array_equal(pred["memory"], pred["defer"])
    stats = []
    for flip in (False, True):
        rec = t.edit(w) if flip else w
        pre = t.state(ctx, trained, rec)
        early = t.state(ctrl, trained, rec)
        post = np.asarray(
            a.c.weights(a.h.channel(rec, coef, "memory"), np.minimum(act, 2), y)
        )

        def rate0(wt):
            return wt[0] / wt.sum(0)

        key = "after" if flip else "memory"
        np.testing.assert_array_equal(
            first[key], g.vote(a.c.mix(h.project(view, trained[1][2], R), early))
        )
        np.testing.assert_array_equal(pred[key], g.vote(a.c.mix(paths, post)))
        stats.extend(
            [
                int((abs(rate0(early) - rate0(pre)) > 1e-12).sum()),
                int(((abs(rate0(post) - rate0(early)) > 1e-12) & req).sum()),
                int(((pred[key] != g.vote(a.c.mix(paths, early))) & req).sum()),
            ]
        )
    out = {key: np.where(req, z, first.get(key, frozen)) for key, z in pred.items()}
    info = {
        "route": a.a.counts(act),
        "timing": [
            int(active.sum()),
            int((ctx[1] < 3).sum()),
            int(need.sum()),
            int((act < 3).sum()),
        ],
        "events": [
            int(req.sum() // 2),
            int(failed.sum()),
            int((safe & active).sum()),
            int((safe & req & allowed).sum()),
        ],
        "policy": np.bincount(action[active & safe], minlength=3).tolist(),
        "diff": stats,
    }
    target = np.where(
        req, h.target(task, seed + 12000, law2), h.target(task, seed, law)
    )
    assert max(err, err2) < 2e-12
    return a.c.b.a.report(
        target,
        task._episode.task._type,
        out,
        error=max(err, err2),
        info=info,
        changed=int((out["memory"] != out["recent"]).sum()),
        conflict=int((out["memory"] != out["none"]).sum()),
    )


def late_control(seed, trained, ctrl, paths, safe, need, fail, est, peer):
    w, act, y = ctrl[:3]
    use = need & (np.random.default_rng(seed + 9000).random(len(y)) >= fail)
    coef = link.compose(trained[0], use, *est[:2])
    obs = np.where(use, y * link.noise(peer, seed + 22000), np.where(safe, 0, y))
    wt = a.c.weights(a.h.channel(w, coef, "memory"), np.minimum(act, 2), obs)
    return g.vote(a.c.mix(paths, wt))


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
