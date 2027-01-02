"""Choose how far to trust inverted signals using separate public histories."""

import json
from copy import copy

import numpy as np
from rtm_repair_memodaydory_birchmoorauk import a, d, f, g, h, s, samples, t, transmit
from rtm_repair_memodaydory_hazeldawntern import posterior

SEEDS = range(187101001, 187101005)


def shrink(r, j):
    return np.where(r < 0, r * (j / 4), r)


def calibrate(seed, k, trained, n):
    bits, truth = samples(seed)
    task = d.job(seed + 3000, k, n)
    R, _ = d.graph(seed + 7000, k, (0.35, 0.65, 0.84, 0.96)[k // 2])
    S, _ = d.graph(seed + 3000, k, 0.16)
    st = s.start(task, trained)
    _w, u, _, rows, q = st
    use = f.certificate(u, R) & t.active(u, task.size) & ~f.certificate(u, S)
    ctx, v, _ = s.finish(task, trained, st, np.where(use, q, 3))
    labels = np.random.default_rng(seed + 4000).integers(4, size=len(u))
    # The simulator corrupts probes. Only bits and received signs enter selection.
    y = ctx[2] * np.where(
        np.random.default_rng(seed + 6000).random(len(u)) < (1 + truth[labels]) / 2,
        1.0,
        -1.0,
    )
    return choose(
        rows,
        np.minimum(ctx[1], 2),
        v,
        h.project(v, trained[1][2], S),
        y,
        posterior(bits)[labels],
    )


def choose(rows, idx, v, paths, y, r):
    options = []
    for j in range(5):
        wt = a.c.weights(rows, idx, y * shrink(r, j))
        p = a.f.b.d.norm(a.c.mix(paths, wt))
        if j == 4:
            ref = p
        z = g.vote(p)
        risk = float(((1 - v.u) * (z != g.public(v))).sum())
        options.append((z, risk))
    values = [
        ref[np.arange(len(z)), z].reshape(-1, 2).prod(1).sum() for z, _ in options
    ]
    return max(
        (i for i, (_, risk) in enumerate(options) if risk <= options[0][1]),
        key=lambda i: values[i],
    )


def trial(
    seed,
    k,
    trained,
    n=256,
):
    j = calibrate(seed, k, trained, n)

    def estimate(bits):
        return shrink(posterior(bits), j)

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
    received, linkstats = transmit(take, obs, seed, estimate)
    received["bayes"] = transmit(take, obs, seed, posterior)[0]["memory"]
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
        "choice": [int(j == i) for i in range(5)],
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
