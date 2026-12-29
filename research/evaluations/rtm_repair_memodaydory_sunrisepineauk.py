"""Ask a second routing question only after withholding evidence."""

import json

import numpy as np
import rtm_repair_memodaydory_heatherbrooklark as f
import rtm_repair_memodaydory_stonewoodswift as gate
from rtm_repair_memodaydory_heatherbrooklark import a, d, g, h, m, s, t

SEEDS = range(185701001, 185701005)


def fit(seed, trained, n=256):
    param = gate.fit(seed, trained, n)
    data, noise = m.calibration(
        seed, trained, None, n, lambda st, _: {"typeonly": st[1]}
    )
    return param, m.cut(data["typeonly"], noise, 0.10)


def plan(seed, st, params, R):
    q = st[-1]
    flag = f.certificate(st[1], R)
    selected = gate.locate(seed, st, params[0])
    typed = m.skip(st[1], m.random(seed, len(q)), params[1])
    return {
        "full": q,
        "memory": np.where(flag, 3, selected),
        "publicgate": np.where(flag, 3, q),
        "adaptive": selected,
        "typeonly": np.where(typed, 3, q),
    }


def later(v, ctx, r, trained, R, mask):
    if not mask.any():
        return (np.array([], int),) * 2
    view = d.e.subset(v, mask)
    parts = h.project(view, trained[1][2], R)

    def apply(weights):
        return g.vote(a.c.mix(parts, [w[mask] for w in weights]))

    return apply(r), apply(t.state(ctx, trained, t.edit(ctx[0])))


def trial(seed, k, trained, params, n=256, planner=plan):
    R, law = d.graph(seed, k, (0.10, 0.50, 0.90, 1.0)[k // 2])
    pred, info = {}, {}
    err = 0.0
    task = d.job(seed, k, n)
    st = s.start(task, trained)
    choices = planner(seed, st, params, R)
    S, law2 = d.graph(seed + 12000, k)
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
