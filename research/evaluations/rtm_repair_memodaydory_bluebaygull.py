"""Use the inferred type and the old order to select which state transitions to run."""

import json

import numpy as np
import rtm_repair_memodaydory_oaktidefalcon as s
from rtm_repair_memodaydory_mistfordfinch import c, d, e, g
from rtm_repair_memodaydory_oaktidefalcon import a, b, m, t

SEEDS = range(165101001, 165101005)


def config(k):
    return (6, 12)[k // 4], s.RATES[k % 4]


def pair(z):
    x, y = z[::2], z[1::2]
    mx = x.max(1)
    my = y.max(1)
    threshold = mx * my - d.TOL
    l = (x * my[:, None] >= threshold[:, None]).argmax(1)
    r = (y * x[np.arange(len(x)), l, None] >= threshold[:, None]).argmax(1)
    return np.column_stack([l, r]).ravel()


def sub(x, ids):
    return x._replace(mode=x.mode[ids], left=x.left[ids], right=x.right[ids])


def subset(x, model, idx, u):
    _kind, base, matrix = model
    inv = x.inv[idx]
    obs = sub(x.x, idx)
    log = type(x.log)(*(v[:, idx] for v in x.log))
    old = b.coordinates(inv, obs)
    p = e.belief(base, e.kernel(base, x.size), old, b.align(inv, log))
    mass = d.rows(e.kernel(matrix, x.size), old)
    return b.channels(obs, inv, matrix.kernel, mass, p, u[idx]).transpose(1, 0, 2)


def prepare(x, model, select):
    kind = model[0]
    pc = c.posterior(kind.rate, x.typ)
    u = c.u(x.task, kind, pc)
    stop = (1.0 - 2 * u > x.size * d.TOL) if select else np.zeros_like(u, bool)
    idx = np.flatnonzero(~stop)
    parts = subset(x, model, idx, u)
    active = parts[0].sum(1) > 0 if select else np.ones(len(idx), bool)
    return u, idx, active, parts


def decide(x, cache, w, arm):
    u, idx, active, parts = cache
    if arm == "memory":
        raw = s.internal(parts, w)
    elif arm == "residual":
        old, new = parts
        r = s.retention(w)[:, None]
        raw = (old + new) * 0.5 + (r - 0.5) * (old - new)
    elif arm == "output":
        old, new = parts
        raw = s.mix(
            (d.norm(np.where(old.sum(1, keepdims=True) > 0, old, new)), d.norm(new)),
            s.retention(w),
        )
    else:
        raw = s.mix(parts, s.retention(w))
    if len(idx) == len(u):
        return (t.vote(raw) if arm == "dense" else pair(d.norm(raw))), False
    result = g.general(x.x)
    z = d.norm(raw)
    # The other maximum lies in [1-u,1] for a skipped row.
    active = np.zeros(len(u), bool)
    active[idx] = True
    both = active & active[np.arange(len(u)) ^ 1]
    multi = both[idx]
    if multi.any():
        result[idx[multi]] = pair(z[multi])
    solo = idx[~multi]
    fallback = False
    if len(solo):
        v = z[~multi]
        hi = d.vote(v)
        lo = (v >= v.max(1, keepdims=True) - d.TOL / (1 - u[solo ^ 1, None])).argmax(1)
        result[solo] = hi
        fallback = not np.array_equal(hi, lo)
    return result, fallback


def infer(x, model, log, params, arm):
    select = arm in ("memory", "direct")
    cache = prepare(x, model, select)
    u, idx, active, _parts = cache
    h, gamma = params
    fn = m.filter_state if arm == "memory" else m.direct
    w = np.full(len(idx), 0.5)
    w[active] = fn(m.odds(log[:, idx[active]], g=gamma), h)
    y, fallback = decide(x, cache, w, arm)
    if fallback:
        return infer(x, model, log, params, "dense")
    return y, np.array(
        [len(u) - len(idx), len(idx) - int(active.sum()), int(active.sum())]
    )


def trial(seed, k, model, n=2048):
    size, h = config(k)
    params = s.calibrate(seed, h)
    job = s.Snapshot(seed, n, size, h)
    log = job.observe()
    x = job.t
    memory, cnt = infer(x, model, log, params, "memory")
    pred = {"memory": memory}
    for arm in ("direct", "dense", "residual", "output"):
        pred[arm] = infer(x, model, log, params, arm)[0]
        if arm != "output":
            np.testing.assert_array_equal(pred[arm], memory)
    vals, p, pc, u = b.features(x, model)
    w = m.filter_state(m.odds(log, g=params[1]), params[0])

    def raw(p, u, w):
        parts = b.channels(x.x, x.inv, model[2].kernel, vals, p, u).transpose(1, 0, 2)
        return s.mix(parts, s.retention(w))

    ref = raw(p, u, w)
    err = float(
        abs(
            d.norm(ref)
            - d.norm(raw(p, u, m.direct(m.odds(log, g=params[1]), params[0])))
        ).max()
    )
    assert err < 2.0e-12
    np.testing.assert_array_equal(t.vote(ref), memory)
    for key, o, j, z in [
        ("flat", p, u, w * 0 + 0.5),
        ("invert", p, u, 1 - w),
        ("remove", p * 0 + 0.5, u, w),
        ("reverse", 1 - p, u, w),
        ("no_type", p, c.u(x.task, model[0], 0.5), w),
        ("flip_type", p, c.u(x.task, model[0], 1 - pc), w),
    ]:
        pred[key] = t.vote(raw(o, j, z))
    assert cnt.sum() == 2 * n
    return x.evaluate(
        pred,
        error=err,
        params=list(params),
        tied=int(cnt[0]),
        conflict=int(cnt[1]),
        changed=int(cnt[2]),
    )


def batch(seed):
    model = b.fit(seed)
    return [0, [trial(seed + 100 * k, k, model) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
