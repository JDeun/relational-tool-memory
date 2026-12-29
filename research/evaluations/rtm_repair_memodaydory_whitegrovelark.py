"""Use two known inputs on each local calibration device to disentangle reliability."""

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

SEEDS = range(188701001, 188701005)


def proxy(device, seed, n):
    # Reference port has the response law of diagnostic 0 and a known sign.
    rng = np.random.default_rng(seed)
    sent = rng.choice([-1.0, 1.0], n)
    a0, b0 = device._coef[:, 0]
    observed = sent * np.where(
        rng.random(len(sent)) < (1 + a0 + b0 * device._cause[:n]) / 2, 1.0, -1.0
    )
    return observed * sent


def recover(y, z, coef):
    alpha, delta = coef
    v = (z - alpha) / delta
    m = v.mean()
    if abs(m) >= 0.99:
        return float(y.mean()), 0.0, float(y.mean())
    slope = ((y * v).mean() - m * y.mean()) / (1 - m * m)
    r = y.mean() - slope * m
    p, q = np.clip([r + slope, r - slope], -0.995, 0.995)
    return float((p + q) / 2), float((p - q) / 2), float(y.mean())


def paired(seed, k, trained, n=512):
    dev = d.job(seed + 3000, k, n)
    hist = dev.observe().d
    ref = np.random.default_rng(seed + 4000).choice([-1.0, 1.0], len(hist))
    obs = ref * noise(dev, seed + 6000)
    y = ref * obs
    z = proxy(dev, seed + 7000, n)
    return recover(y[:n], z[:n], trained[0][:, 0]), fit(hist, y)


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
