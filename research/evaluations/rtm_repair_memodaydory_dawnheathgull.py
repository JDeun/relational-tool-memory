"""A separate downstream routing task after the same real diagnostic."""

import json

import numpy as np
import rtm_repair_memodaydory_icefieldlark as s
import rtm_repair_memodaydory_sunfieldtern as c
from rtm_repair_memodaydory_icefieldlark import a, t

SEEDS = range(182501001, 182501005)
WIDTH = (48, 96, 160, 256)


def graph(seed, k, n=4096):
    size = s.SIZES[k // 2]
    width = WIDTH[k // 2]
    rng = np.random.default_rng(seed + 14000)
    row = np.arange(size)
    primary = rng.integers(width, size=size)
    secondary = (primary + rng.integers(1, width, size=size)) % width
    w = rng.uniform(0.55, 0.85, size)
    law = np.full((size, width), 0.08 / width)
    law[row, primary] += w
    law[row, secondary] += 0.92 - w
    train = np.random.default_rng(seed + 16000)
    counts = np.array([train.multinomial(n, p) for p in law])
    return (counts + 0.01) / (n + width * 0.01), law


def target(x, seed, law):
    rng = np.random.default_rng(seed + 18000)
    src = x.task.target(x.w)
    draw = rng.random(len(src))
    cdf = law.cumsum(1)
    cdf[:, -1] = 1
    dest = (cdf[src] < draw[:, None]).sum(1)
    return np.where(x.task._type, dest, src)


def public(v):
    return v.labels[np.arange(len(v.u)), v.public]


def project(v, op, R):
    tool = a.f.channels(v._replace(u=np.ones_like(v.u)), op)
    N = len(v.u)
    out = np.zeros((2, N, R.shape[1]))
    for j in range(5):
        out += tool[:, :, j, None] * R[v.labels[:, j]]
    out *= v.u[:, None]
    out[:, np.arange(N), public(v)] += (1 - v.u) * tool.sum(2)
    return out


def wide(v, op, R):
    n = len(v.u)
    tool = a.f.channels(v._replace(u=np.ones_like(v.u)), op)
    x = np.zeros((2, n, len(R)))
    for i in (0, 1):
        np.put_along_axis(x[i], v.labels, tool[i], axis=1)
    out = (x @ R) * v.u[:, None]
    out[:, np.arange(n), public(v)] += (1 - v.u) * x.sum(2)
    return out


def vote(mass):
    return a.f.vote(np.broadcast_to(np.arange(mass.shape[1]), mass.shape), mass)


def evaluate(ctx, v, r, trained, R):
    w, act, y, _, _ = ctx
    idx = np.minimum(act, 2)
    coef, model = trained
    paths = project(v, model[2], R)
    raw = a.c.mix(paths, r)
    full = wide(v, model[2], R)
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
    after = vote(a.c.mix(paths, t.state(ctx, trained, t.edit(w))))
    return pred, err, after


def report(seed, ctx, law, pred, err, info):
    assert err < 2e-12
    x = ctx[3]
    out = pred["memory"]
    return a.c.b.a.report(
        target(x, seed, law),
        x.task._type,
        pred,
        error=err,
        info=info,
        changed=int((out != pred["recent"]).sum()),
        conflict=int((out != pred["none"]).sum()),
    )


def local(state, trained, size):
    w, u, p, _rows, q = state
    r = c.states(w, trained[0], q, t.active(u, size))

    def terms():
        for mode, prob in enumerate(p):
            for gap in range(-2, 3):
                v = a.f.View(
                    None, np.full(len(u), gap), np.full(len(u), 2 + mode * gap), prob, u
                )
                yield a.f.channels(v, trained[1][2])

    skip, _ = c.compute(r, terms())
    return np.where(skip, 3, q)


def compare(seed, k, n, trained, policy, R):
    ctx, v, r = s.event(seed, k, n, trained, policy)
    rows = t.history(ctx, v, trained, 0)
    paths = project(v, trained[1][2], R)
    ans = vote(a.c.mix(paths, r))
    after = vote(a.c.mix(paths, t.state(ctx, trained, t.edit(ctx[0]))))
    return ctx, rows, ans, after


def trial(seed, k, trained, n=512):
    R, law = graph(seed, k)
    ctx, v, r = s.event(seed, k, n, trained)
    pred, err, after = evaluate(ctx, v, r, trained, R)
    row = t.history(ctx, v, trained, 0)
    other, first, ans, post = compare(seed, k, n, trained, local, R)
    diff = t.changes(first, row)
    assert diff[:2] == [0, 0]
    pred["local"] = ans
    pred["after"] = after
    pred["post"] = post
    info = {
        "route": a.a.counts(ctx[1]),
        "skip": a.a.counts(other[1]),
        "drift": diff,
        "terminal": [
            int((x != y).sum()) for x, y in [(ans, pred["memory"]), (post, after)]
        ],
    }
    return report(seed, ctx, law, pred, err, info)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
