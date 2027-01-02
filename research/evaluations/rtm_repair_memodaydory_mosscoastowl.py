"""Combine type and orientation beliefs before a three-output activation."""

import json

import numpy as np
import rtm_repair_memodaydory_heathcliffheron as c
import rtm_repair_memodaydory_highgrovefinch as f
from rtm_repair_memodaydory_highgrovefinch import a, d, e, q

SEEDS = range(161301001, 161301005)


def job(seed, k, n):
    rng = np.random.default_rng(seed)
    return c.Session(rng, n, 0), d.World(rng, n, d.SIZE[k % 4], d.law(k))


def index(x, n):
    return (x.mode * n + x.left) * n + x.right


def general(x):
    return np.where(x.mode, x.right, x.left)


def table(mat):
    n = len(mat)
    code = np.arange(2 * n * n)
    x = q.Target(code // (n * n), code // n % n, code % n, False)
    t = d.rows(mat, x)
    g = general(x)
    support = (t.sum(1) > 0) | (np.arange(n) == g[:, None])
    assert support.sum(1).max() <= 3
    key = np.sort(np.where(support, np.arange(n), n), axis=1)[:, :3]
    vals = (
        np.take_along_axis(t, np.minimum(key, n - 1)[:, None], axis=2)
        * (key < n)[:, None]
    )
    return key, vals, key == g[:, None]


def compact(cache, idx, p, u):
    key, t, g = cache
    v = t[idx]
    raw = p[:, None] * v[:, 0] + (1 - p[:, None]) * v[:, 1]
    out = u[:, None] * d.norm(raw) + (1 - u[:, None]) * g[idx]
    ids = key[idx]
    return ids[np.arange(len(idx)), d.vote(out)], ids, out


def dense(t, g, p, u):
    return u[:, None] * d.mix(t, p) + (1 - u[:, None]) * g


def internal(t, g, p, u):
    r = 2 * p[:, None] - 1
    b = t[:, 0] + t[:, 1] + r * (t[:, 0] - t[:, 1])
    h = u[:, None] * b + (1 - u[:, None]) * b.sum(1, keepdims=True) * g
    return d.norm(np.maximum(0, h))


def trial(seed, k, models, n=2048):
    kind, base, m, em = models
    task, w = job(seed, k, n)
    x = w.x
    log = w.record()
    p = e.belief(base, e.kernel(base, w.size), x, log)
    pc = c.posterior(kind.rate, task.past.run("flip"))
    u = c.u(task, kind, pc)
    mat = e.kernel(m, w.size)
    t = d.rows(mat, x)
    g = np.arange(w.size) == general(x)[:, None]
    z = internal(t, g, p, u)
    ref = dense(t, g, p, u)
    out, ids, scores = compact(table(mat), index(x, w.size), p, u)
    full = np.zeros((2 * n, w.size + 1))
    np.put_along_axis(full, ids, scores, axis=1)
    err = max(float(abs(z - ref).max()), float(abs(z - full[:, :-1]).max()))
    assert err < 2.0e-12
    for v in (p, 1 - p):
        np.testing.assert_array_equal(d.vote(internal(t, g, v, 0 * u)), general(x))
    pred = {"memory": d.vote(z), "direct": d.vote(ref), "compact": out}
    for key in ("direct", "compact"):
        np.testing.assert_array_equal(pred[key], pred["memory"])
    for key, op in {"count": em, "moment": base}.items():
        pred[key] = d.vote(dense(d.rows(e.kernel(op, w.size), x), g, p, u))
    pred["output"] = d.vote(dense(d.norm(t), g, p, u))
    for key, r in {"remove": np.full_like(p, 0.5), "invert": 1 - p}.items():
        pred[key] = d.vote(internal(t, g, r, u))
    for key, v in {
        "no_type": c.u(task, kind, 0.5),
        "wrong_type": c.u(task, kind, 1 - pc),
        "hard": (u > 0.5).astype(float),
    }.items():
        pred[key] = d.vote(internal(t, g, p, v))
    pair = (x.left[:, None] == np.arange(w.size)) | (
        x.right[:, None] == np.arange(w.size)
    )
    pred["pair"] = d.vote(np.where(pair, z, -1.0))
    assert task.past.calls == 16 * n and w.calls == 16 * n
    return a.report(
        task.target(w),
        task._type,
        pred,
        error=err,
        conflict=int((~pair[np.arange(2 * n), pred["memory"]]).sum()),
        changed=int((pred["memory"] != pred["remove"]).sum()),
        tied=int((pred["memory"] != pred["no_type"]).sum()),
    )


def batch(seed):
    kind = c.fit(seed)
    models = []
    for g in (0, 1):
        base, m, _ = f.train(seed, g)
        _, em, _ = f.train(seed, g, "count")
        models.append((kind, base, m, em))
    return [kind.rate, [trial(seed + 100 * k, k, models[k // 4]) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
