"""Stress a reversal of the relation on auxiliary calibration devices."""

import json
from copy import copy

import numpy as np
from rtm_repair_memodaydory_rainwoodlark import (
    a,
    compose,
    d,
    evaluate,
    f,
    fit,
    g,
    h,
    noise,
    s,
    t,
)

SEEDS = range(188501001, 188501005)


def signals(device, r, l, other=False):
    hist = device.observe().d
    ref = np.random.default_rng(r).choice([-1.0, 1.0], len(hist))
    if other:
        rate = 0.05 - 0.90 * device._cause
        out = ref * np.where(
            np.random.default_rng(l).random(len(hist)) < (1 + rate) / 2, 1.0, -1.0
        )
    else:
        out = ref * noise(device, l)
    return hist, ref * out


def transfer(seed, k, n=512):
    home = signals(d.job(seed + 3000, k, n), seed + 4000, seed + 6000)
    aux = signals(d.job(seed + 5000, k | 1, n // 2), seed + 9000, seed + 7000, True)
    mixed = [np.concatenate([x[:n], y]) for x, y in zip(home, aux)]
    rank = [int(np.ptp(b[0]) < 1e-10) for b in (home, mixed)]
    return fit(*mixed), fit(*home), rank


def trial(
    seed,
    k,
    trained,
    n=256,
):
    (bias, slope, mean), local, rank = transfer(seed, k)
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
    localwt = a.c.weights(a.h.channel(w, localcoef, "memory"), np.minimum(act, 2), y)
    pred["local"] = g.vote(a.c.mix(paths, localwt))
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
        "rank": rank,
        "weight": [bias, slope, mean, *local],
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
