"""Learn a pair gate and route only unresolved rows to the next block."""

import json

import numpy as np
import rtm_repair_memodaydory_redwoodswallow as e
from rtm_repair_memodaydory_redwoodswallow import a, b, c, d, t

SEEDS = range(181501001, 181501005)


def features(w, u, q, coef):
    m, p, r = a.h.channel(w, coef, "memory")
    idx = q, np.arange(len(q))
    pp = p[idx]
    rho = r[idx] - m * pp
    features = np.stack(
        [
            u,
            w.d,
            m,
            w.z.q,
            pp,
            rho,
            abs(rho),
            abs(m),
            w.z.old.sum(0) / 4,
            w.z.recent.sum(0) / 4,
        ],
        1,
    )
    x, y = features[::2], features[1::2]
    return np.column_stack([x + y, abs(x - y), np.ones(len(x))])


def design(x, proj):
    return np.column_stack((x, np.tanh(x @ proj)))


def train(seed, trained, z, n=256):
    coef, model = trained
    chunks = []
    labels = []
    for k in range(8):
        task = t.job(seed + 8000 + k * 100, k, n)
        w = task.observe()
        s = task._episode
        u = a.e.types(s, model[0])
        log = (s.inv, s.log, task.size)
        _, mask, _ = e.plan(w, u, log, model, coef, z)
        loc = d.selector(w, u, log, model, coef)
        chunks.append(features(w, u, loc, coef))
        labels.append(mask[::2])
    x = np.vstack(chunks)
    proj = np.random.default_rng(seed + 4000).normal(0, 0.5, (x.shape[1], 32))
    v = design(x, proj)
    read = np.linalg.solve(v.T @ v + np.eye(v.shape[1]), v.T @ np.concatenate(labels))
    return proj, read


def subset(w, j):
    z = type(w.z)(*(v[..., j] for v in w.z))
    return w._replace(z=z, d=w.d[j], u=w.u[j], lam=w.lam[j])


def plan(w, u, log, model, coef, z, gate):
    q = d.selector(w, u, log, model, coef)
    proj, read = gate
    score = design(features(w, u, q, coef), proj) @ read
    use = np.repeat(score >= 0.4, 2)
    skip = np.zeros(len(q), bool)
    labels = np.zeros((10, len(q)), np.uint8)
    if use.any():
        inv, records, size = log
        sublog = inv[use], type(records)(*(v[:, use] for v in records)), size
        r = c.states(subset(w, use), coef, q[use], t.active(u[use], size))
        skip[use], labels[:, use] = e.bank(
            e.bound(r), b.cases(u[use], sublog, model, z)
        )
    return np.where(skip, 3, q), skip, labels, int(use.sum())


def prepare(v, mode, model, z, skip, table):
    out = np.empty(len(skip), dtype=v.labels.dtype)
    out[skip] = e.lookup(table, skip, v, mode)
    keep = ~skip
    thin = a.i.adjust(type(v)(*(x[keep] for x in v)), z)
    return out, keep, thin.labels, a.f.channels(thin, model[2])


def read(cache, w, act, y, coef):
    frozen, keep, names, parts = cache
    out = frozen.copy()
    if keep.any():
        state = a.h.channel(subset(w, keep), coef, "memory")
        weights = a.c.weights(state, np.minimum(act[keep], 2), y[keep])
        out[keep] = a.f.vote(names, a.c.mix(parts, weights))
    return out


def trial(seed, k, trained, z, gate, n=2048):
    saved = []

    def rule(w, u, log, model, coef):
        q, skip, labels, num = plan(w, u, log, model, coef, z, gate)
        saved.extend([skip, labels, num])
        return q

    ctx, v = t.event(seed, k, n, trained, rule)
    skip, labels, num = saved
    cache = prepare(v, ctx[3].x.mode, trained[1], z, skip, labels)
    rows = t.history(ctx, v, trained, z)
    for w, ref in zip([ctx[0], t.edit(ctx[0])], rows):
        np.testing.assert_array_equal(
            read(cache, w, ctx[1], ctx[2], trained[0]), ref[0]
        )
    pred, err = a.controls(ctx, trained, z, rows[0][0])
    base, vb = t.event(seed, k, n, trained, t.full)
    before = t.history(base, vb, trained, z)
    plain, vp = t.event(seed, k, n, trained, e.gate(z))
    direct = t.history(plain, vp, trained, z)
    pred.update(
        always=before[0][0],
        after=rows[1][0],
        refedit=before[1][0],
        untrained=direct[0][0],
    )
    info = {
        "route": a.a.counts(ctx[1]),
        "original": a.a.counts(base[1]),
        "drift": t.changes(rows, before),
        "untrained": a.a.counts(plain[1]) + t.changes(direct, before),
        "layer": [num, int(skip.sum()), int(cache[1].sum())],
    }
    assert info["drift"][:2] == [0, 0]
    return a.c.report(ctx[3], pred, err, info)


def batch(seed):
    trained = a.c.fit(seed)
    params = t.fit(seed, trained)
    net = train(seed, trained, params[1])
    return [
        params,
        [trial(seed + 100 * k, k, trained, params[1], net) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
