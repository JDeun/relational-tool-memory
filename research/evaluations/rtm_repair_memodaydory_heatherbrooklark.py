"""Avoid intervention and projection only for certified public pairs."""

import json

import numpy as np
import rtm_repair_memodaydory_northshoretern as m
from rtm_repair_memodaydory_northshoretern import a, d, g, h, s, t

SEEDS = range(185101001, 185101005)


def certificate(u, R):
    good = 1 - u - u * R.max() > (R.shape[2] + 1) * 1e-12
    return np.repeat(good.reshape(-1, 2).all(1), 2)


def prepare(v, op, R, safe):
    keep = ~safe
    public = g.public(v)
    if safe.all():
        return public, keep, ()
    return public, keep, d.prepare(d.e.subset(v, keep), op, R)


def read(bank, r, v, R):
    pub, keep, cache = bank
    out = pub.copy()
    mask = np.zeros(len(pub), bool)
    if len(cache):
        out[keep], mask[keep] = d.read(
            cache, [z[keep] for z in r], d.e.subset(v, keep), R
        )
    return out, mask


def verify(ctx, v, r, trained, R, safe, ans, post):
    cache = prepare(v, trained[1][2], R, safe)
    rev = t.state(ctx, trained, t.edit(ctx[0]))
    for wt, ref in ((r, ans), (rev, post), (r, ans), (rev, post)):
        out, _ = read(cache, wt, v, R)
        np.testing.assert_array_equal(out, ref)


def trial(seed, k, trained, params, n=256):
    R, law = d.graph(seed, k, (0.10, 0.50, 0.90, 1.0)[k // 2])
    pred, info = {}, {}
    err = 0.0
    task = d.job(seed, k, n)
    st = s.start(task, trained)
    safe = certificate(st[1], R)
    choices = m.plan(seed, st, params)
    choices["learned"] = choices.pop("memory")
    choices["memory"] = np.where(safe, 3, st[-1])
    for key, loc in choices.items():
        peer = task if key == "memory" else d.job(seed, k, n)
        init = st if key == "memory" else s.start(peer, trained)
        ctx, v, r = s.finish(peer, trained, init, loc)
        if key == "memory":
            base, err = h.evaluate(ctx, v, r, trained, R)
            pred.update(base)
            ans, post = base["memory"], base["after"]
            info["route"] = a.a.counts(ctx[1])
            verify(ctx, v, r, trained, R, safe, ans, post)
            info["public"] = [
                int(safe.sum()),
                int((safe & t.active(st[1], task.size)).sum()),
            ]
        else:
            paths = h.project(v, trained[1][2], R)
            ans = g.vote(a.c.mix(paths, r))
            post = g.vote(a.c.mix(paths, t.state(ctx, trained, t.edit(ctx[0]))))
            pred[key] = ans
        if key == "full":
            ref = ans, post, r
        info["decision_" + key] = a.a.counts(ctx[1]) + m.compare(ans, post, r, ref)
    assert info["decision_memory"][4:7] == [0, 0, 0]
    return h.report(task, seed, law, pred, err, info)


def batch(seed):
    trained = a.c.fit(seed)
    params = m.fit(seed, trained)
    return [
        list(d.WIDTH),
        [trial(seed + 100 * k, k, trained, params) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
