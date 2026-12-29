"""Calibrate a single-device decision without access to the evaluation batch."""

import json

import numpy as np
import rtm_repair_memodaydory_glenorchardwren as d
import rtm_repair_memodaydory_rockgardenwren as old
from rtm_repair_memodaydory_glenorchardwren import a, g, h, s, t

SEEDS = range(184901001, 184901005)


def changes(ctx, v, trained, R):
    w, act, y = ctx[:3]
    paths = h.project(v, trained[1][2], R)

    def compare(w):
        rows = a.h.channel(w, trained[0], "memory")

        def answer(reply):
            return g.vote(a.c.mix(paths, a.c.weights(rows, np.minimum(act, 2), reply)))

        return answer(y) != answer(np.zeros_like(y))

    return compare(w) | compare(t.edit(w))


def examples(seed, trained, n=256):
    for k in range(8):
        z = seed + 5000 + 100 * k
        task = d.job(z, k, n)
        R, _ = d.graph(z, k)
        st = s.start(task, trained)
        ctx, v, _ = s.finish(task, trained, st, st[-1])
        ok = ctx[1] < 3
        yield st, ok, changes(ctx, v, trained, R)


def train(seed, trained, n=256):
    X, Y = zip(
        *[(old.features(*st)[ok], y[ok]) for st, ok, y in examples(seed, trained, n)]
    )
    X = np.vstack(X)
    proj = np.random.default_rng(seed + 1000).normal(0, 0.5, (X.shape[1], 32))
    V = old.basis(X, proj)
    return proj, np.linalg.solve(V.T @ V + np.eye(V.shape[1]), V.T @ np.concatenate(Y))


def scores(st, net):
    _, u, _, (m, P, Q), q = st
    j = q, np.arange(len(u))
    return {
        "memory": old.basis(old.features(*st), net[0]) @ net[1],
        "weighted": u * abs(Q[j] - m * P[j]),
        "typeonly": u,
        "random": np.zeros(len(u)),
    }


def random(seed, n):
    return np.random.default_rng(seed + 4000).random(n)


def cut(x, noise, fraction):
    ix = np.lexsort((noise, x))[int(fraction * len(x))]
    return float(x[ix]), float(noise[ix])


def skip(v, noise, threshold):
    x, z = threshold
    return (v < x) | ((v == x) & (noise < z))


def calibration(seed, trained, net, n=256, score=scores):
    data = {}
    noise = []
    for k in range(8):
        z = seed + 3000 + 100 * k
        task = d.job(z, k, n)
        st = s.start(task, trained)
        active = t.active(st[1], task.size)
        for key, val in score(st, net).items():
            data.setdefault(key, []).append(val[active])
        noise.append(random(z, task.n)[active])
    return {k: np.concatenate(v) for k, v in data.items()}, np.concatenate(noise)


def fit(seed, trained, n=256):
    net = train(seed, trained, n)
    data, z = calibration(seed, trained, net, n)
    return net, {k: cut(v, z, 0.10) for k, v in data.items()}


def plan(seed, st, params, score=scores):
    net, limits = params
    q = st[-1]
    z = random(seed, len(q))
    return dict(
        full=q,
        **{k: np.where(skip(v, z, limits[k]), 3, q) for k, v in score(st, net).items()},
    )


def compare(ans, post, r, ref):
    u, v, w = ref

    def prob(r):
        return r[0] / (r[0] + r[1])

    b, c = ans != u, post != v
    return [
        int(b.sum()),
        int(c.sum()),
        int((b | c).reshape(-1, 2).any(1).sum()),
        int((abs(prob(r) - prob(w)) > 1e-12).sum()),
    ]


def trial(seed, k, trained, params, n=256, planner=plan, flat=0.10):
    R, law = d.graph(seed, k, flat)
    pred, info = {}, {}
    err = 0.0
    task = d.job(seed, k, n)
    st = s.start(task, trained)
    choices = planner(seed, st, params)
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
        if key == "full":
            ref = ans, post, r
        info["decision_" + key] = a.a.counts(ctx[1]) + compare(ans, post, r, ref)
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
