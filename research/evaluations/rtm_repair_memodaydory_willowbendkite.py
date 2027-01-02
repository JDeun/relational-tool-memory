"""Use posterior dominance across two prospective questions."""

import json

import numpy as np
import rtm_repair_memodaydory_beechplainowl as b
from rtm_repair_memodaydory_beechplainowl import a, g, h, s, t

SEEDS = range(184501001, 184501005)


def dominant(rows):
    weights = np.asarray(list(a.j.v.branches(rows)))
    assert np.all(weights.sum(1) > 0)
    end = weights[:, 0] / weights.sum(1)
    lo, hi = end.min(0), end.max(0)
    valid = (lo == lo.min(0)) & (hi == hi.max(0))
    return valid.any(0), valid.argmax(0)


def plan(st, order, op, R, S):
    _, u, p, rows, _ = st
    active = t.active(u, len(R[0]))
    ready, loc = dominant(rows)
    mask = active & ~ready
    first = loc.copy()
    if mask.any():
        args = (
            u[mask],
            [v[mask] for v in p],
            tuple(v[..., mask] for v in rows),
            order[mask],
            op,
        )
        f = b.values(*args, R)
        z = b.values(*args, S)
        loc[mask] = b.pick((f + z) / 2)
        first[mask] = b.pick(f)
    return loc, first, [int(active.sum()), int(mask.sum()), int((loc != first).sum())]


def trial(seed, k, trained, n=256):
    R, law = h.graph(seed, k)
    S, other = h.graph(seed + 1000, k)
    task = h.job(seed, k, n)
    st = s.start(task, trained)
    loc, first, counts = plan(st, task._episode.inv.argsort(1), trained[1][2], R, S)
    info = {"search": counts}
    extra = {}
    for key, q in {
        "memory": loc,
        "primary": first,
        "name": st[-1],
        "random": a.e.h.choose(seed, task.n),
    }.items():
        peer = task if key == "memory" else h.job(seed, k, n)
        init = st if key == "memory" else s.start(peer, trained)
        ctx, v, r = s.finish(peer, trained, init, q)
        if key == "memory":
            pred, err = h.evaluate(ctx, v, r, trained, R)
            info["route"] = a.a.counts(ctx[1])
        else:
            assert a.a.counts(ctx[1])[-1] == info["route"][-1]
            pred[key] = g.vote(a.c.mix(h.project(v, trained[1][2], R), r))
        extra[key] = g.vote(a.c.mix(h.project(v, trained[1][2], S), r))
    y = h.target(task, seed, law)
    z = h.target(task, seed + 1000, other)
    for key, x in extra.items():
        ok = (z == x).reshape(-1, 2)
        info["next_" + key] = [
            int(ok[:, 0].sum()),
            int(ok[:, 1].sum()),
            int(ok.all(1).sum()),
            int((ok & (y == pred[key]).reshape(-1, 2)).all(1).sum()),
        ]
    assert err < 2e-12
    return a.c.b.a.report(
        y,
        task._episode.task._type,
        pred,
        error=err,
        info=info,
        changed=int((pred["memory"] != pred["recent"]).sum()),
        conflict=int((pred["memory"] != pred["none"]).sum()),
    )


def batch(seed):
    trained = a.c.fit(seed)
    return [list(h.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
