"""Preserve direction and name dependence in the next transition."""

import json

import numpy as np
import rtm_repair_memodaydory_dawnheathgull as g
from rtm_repair_memodaydory_dawnheathgull import a, s, t, vote

SEEDS = range(184101001, 184101005)
SIZES = (8, 10, 12, 14)
WIDTH = (16, 24, 32, 40)


def graph(seed, k, sizes=SIZES, widths=WIDTH, counts=2048, flat=0.10):
    n, K = sizes[k // 2], widths[k // 2]
    rng = np.random.default_rng(seed + 14000)
    size = 2 * n
    first = rng.integers(K, size=size)
    second = (first + rng.integers(1, K, size=size)) % K
    p = rng.uniform(0.48, 0.78, size)
    law = np.full((size, K), flat / K)
    law[np.arange(size), first] += p * (1 - flat) / 0.9
    law[np.arange(size), second] += (0.9 - p) * (1 - flat) / 0.9
    train = np.random.default_rng(seed + 16000)
    est = np.array([train.multinomial(counts, row) for row in law])
    return ((est + 0.01) / (counts + K * 0.01)).reshape(2, n, K), law.reshape(2, n, K)


def target(task, seed, law):
    x = task._episode
    src = x.task.target(x.w)
    cdf = law[(~task._stay).astype(int), src].cumsum(1)
    cdf[:, -1] = 1
    draw = np.random.default_rng(seed + 18000).random(len(src))
    return np.where(x.task._type, (cdf < draw[:, None]).sum(1), src)


def job(seed, k, n, sizes=SIZES):
    return a.f.job(seed, k, n, sizes)


def project(v, op, R, explicit=False):
    tool = a.f.channels(v._replace(u=np.ones_like(v.u)), op)
    if explicit:
        p = np.zeros((2, len(v.u), R.shape[1]))
        for j in range(2):
            np.put_along_axis(p[j], v.labels, tool[j], axis=1)
        raw = p @ R
    else:
        raw = sum(tool[:, :, j, None] * R[:, v.labels[:, j]] for j in range(5))
    raw *= v.u[:, None]
    raw[:, np.arange(len(v.u)), g.public(v)] += tool.sum(2) * (1 - v.u)
    return raw


def replay(ctx, r, paths, trained):
    w, _act, _reply = ctx[:3]
    vals = []
    for record in (w, t.edit(w), w, t.edit(w)):
        weights = t.state(ctx, trained, record)
        vals.append((g.vote(a.c.mix(paths, weights)), weights))
    for l, h in zip(vals[:2], vals[2:]):
        for x, y in zip(l, h):
            np.testing.assert_array_equal(x, y)
    np.testing.assert_allclose(vals[0][1], r, atol=2e-12, rtol=0)
    return vals[1][0]


def evaluate(ctx, v, r, trained, R):
    w, act, y, _, _ = ctx
    idx = np.minimum(act, 2)
    coef, model = trained
    paths = project(v, model[2], R)
    raw = a.c.mix(paths, r)
    full = project(v, model[2], R, True)
    _, ref, err = a.c.validate(full, w, idx, y, coef)
    ctrl = a.c.controls(w, idx, y, coef)
    ctrl["recent"] = a.c.weights(a.h.channel(w, coef, "recent"), idx, y)
    ind = ctrl["independent"]
    extra = a.i.shift(a.c.mix(paths, ind), paths, r[0] - ind[0])
    pred = {key: vote(a.c.mix(paths, wt)) for key, wt in ctrl.items()}
    pred.update(memory=vote(raw), direct=vote(ref), output=vote(extra))
    for val in (extra, ref):
        err = max(err, float(abs(a.f.b.d.norm(val) - a.f.b.d.norm(raw)).max()))
    np.testing.assert_array_equal(pred["memory"], pred["direct"])
    np.testing.assert_array_equal(pred["output"], pred["direct"])

    pred["after"] = replay(ctx, r, paths, trained)
    return pred, err


def report(task, seed, law, pred, err, info):
    assert err < 2e-12
    return a.c.b.a.report(
        target(task, seed, law),
        task._episode.task._type,
        pred,
        error=err,
        info=info,
        changed=int((pred["memory"] != pred["recent"]).sum()),
        conflict=int((pred["memory"] != pred["none"]).sum()),
    )


def trial(seed, k, trained, n=256):
    R, law = graph(seed, k)
    task = job(seed, k, n)
    state = s.start(task, trained)
    ctx, v, r = s.finish(task, trained, state, state[-1])
    pred, err = evaluate(ctx, v, r, trained, R)
    for key, table in (
        ("pooled", np.broadcast_to(R.mean(0), R.shape)),
        ("swap", R[::-1]),
    ):
        pred[key] = g.vote(a.c.mix(project(v, trained[1][2], table), r))
    return report(task, seed, law, pred, err, {"route": a.a.counts(ctx[1])})


def batch(seed):
    trained = a.c.fit(seed)
    return [list(WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
