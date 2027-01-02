"""Estimate the composite channel from paired or repeated reference probes."""

import json
from copy import copy

import numpy as np
from rtm_repair_memodaydory_whitegrovelark import (
    a,
    d,
    evaluate,
    f,
    fit,
    g,
    h,
    recover,
    s,
    t,
)

SEEDS = range(189301001, 189301005)


def channel(coef, slope=0.56, corr=0.0):
    def mean(sign):
        z = coef[0] + coef[1] * sign
        b = 0.04 + slope * sign
        joint = z * b + corr * sign * (1 - np.abs(z)) * (1 - abs(b))
        assert np.all(abs(z + b) - 1 <= joint + 1e-13) and np.all(
            joint <= 1 - abs(z - b) + 1e-13
        )
        return joint

    p, q = mean(1), mean(-1)
    return np.stack([(p + q) / 2, (p - q) / 2])


def delayed(probe, late, slope, corr):
    # Only the simulator uses its own response law. The learner sees selected signs.
    probe._coef = channel(probe._coef, slope, corr)
    return probe.ask(late)


def samples(seed, k, n=768, slope=0.56, corr=0.0):
    dev = d.job(seed + 3000, k, n // 2)
    hist = dev.observe().d
    rng = np.random.default_rng(seed + 4000)
    loc = rng.integers(3, size=n)
    send = rng.choice([-1.0, 1.0], (2, n))
    alpha, beta = channel(dev._coef, slope, corr)
    mu = alpha[loc] + beta[loc] * dev._cause
    av, bv = dev._coef[:, 0]
    ref = av + bv * dev._cause

    def port(code, mean, offset):
        received = code * np.where(
            np.random.default_rng(seed + offset).random(n) < (1 + mean) / 2, 1.0, -1.0
        )
        return code * received

    first = port(send[0], mu, 6000)
    order = np.random.default_rng(seed + 5000).permutation(n)

    def second(count):
        pair = order < count
        return port(send[1], np.where(pair, ref, mu), 7000), pair

    return hist, loc, first, second


def estimate(sample, trained, count):
    hist, loc, x, second = sample
    y, mask = second(count)
    vals = []
    for j in range(3):
        take = loc == j
        use = take & mask
        repeat = take & ~mask
        if use.sum() >= 8:
            par = recover(x[use], y[use], trained[0][:, 0])
        else:
            par = fit(np.r_[hist[take], hist[repeat]], np.r_[x[take], y[repeat]])
        vals.append(par[:2])
    return np.asarray(vals).T


def models(seed, k, trained, slope, corr):
    z = samples(seed, k, 768, slope, corr)
    w = estimate(z, trained, 768)
    hist, loc, x, _ = z
    plain = np.array([fit(hist[loc == j], x[loc == j])[:2] for j in range(3)]).T
    return {
        "memory": w,
        "history": plain,
        "repeated": estimate(z, trained, 0),
        "half": estimate(z, trained, 384),
        "average": np.stack([plain[0], np.zeros(3)]),
    }


def table(seed, k):
    return d.graph(seed, k, (0.4, 0.72, 0.89, 0.98)[k // 2])


def merge(base, late, take):
    return np.where(take, late[:, :, None], base[:, :, None])


def trial(seed, k, trained, n=256, slope=0.56, corr=0.0, learn=models):
    bank = learn(seed, k, trained, slope, corr)
    R, _ = table(seed, k)
    task = d.job(seed, k, n)
    st = s.start(task, trained)
    w, u, _, _, q = st
    safe = f.certificate(u, R)
    probe = copy(task)
    ctx, v, r = s.finish(task, trained, st, np.where(safe, 3, q))
    first = g.vote(a.c.mix(h.project(v, trained[1][2], R), r))
    S, law = d.graph(seed + 12000, k, 0.12)
    take = safe & t.active(u, task.size) & ~f.certificate(u, S)
    assert not (take & (ctx[1] < 3)).any()
    late = np.where(take, q, 3)
    y = np.where(take, delayed(probe, late, slope, corr), ctx[2])
    act = np.minimum(late, ctx[1])
    coef = merge(trained[0], bank["memory"], take)
    pred, err = evaluate(w, act, y, v, trained, S, coef)
    paths = h.project(v, trained[1][2], S)
    for key, val in bank.items():
        if key == "memory":
            continue
        c = merge(trained[0], val, take)
        wt = a.c.weights(a.h.channel(w, c, "memory"), np.minimum(act, 2), y)
        pred[key] = g.vote(a.c.mix(paths, wt))
    pred["omitted"] = g.vote(a.c.mix(paths, r))
    peer = d.job(seed, k, n)
    ctrl, view, wr = s.finish(peer, trained, s.start(peer, trained), q)
    np.testing.assert_array_equal(
        first, g.vote(a.c.mix(h.project(view, trained[1][2], R), wr))
    )
    pred["full"] = g.vote(a.c.mix(h.project(view, trained[1][2], S), wr))
    info = {
        "route": a.a.counts(act),
        "weight": bank["memory"].ravel().tolist(),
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
