"""Posterior routing when a vocabulary reset may affect both devices."""

import json

import numpy as np
import rtm_repair_memodaydory_pineplainfalcon as i
from rtm_repair_memodaydory_pineplainfalcon import a, c, d, e, f, g, q

SEEDS = range(161901001, 161901005)


def decide(x, inv, m, vals, p, u):
    size = vals.shape[-1]
    same = x.left == x.right
    prior = p[:, None]
    trace = np.trace(m.kernel)
    mass = np.where(same, trace, (1 - trace) / (size - 1))
    blind = i.anonymous(m.kernel, x, size, u, prior)
    new = blind * mass[:, None]
    raw = np.take_along_axis(prior * vals[:, 0] + (1 - prior) * vals[:, 1], inv, 1)
    keep = raw.sum(1, keepdims=True)
    gen = np.arange(size) == g.general(x)[:, None]
    old = u[:, None] * raw + (1 - u[:, None]) * keep * gen
    fixed = d.norm(np.where(keep > 0, old, new))
    joint = (
        old[::2, :, None] * old[1::2, None, :] + new[::2, :, None] * new[1::2, None, :]
    )
    joint = d.norm(joint.reshape(-1, size * size))
    best = d.vote(joint)
    vote = np.column_stack([best // size, best % size]).ravel()
    table = joint.reshape(-1, size, size)
    individual = np.column_stack([d.vote(table.sum(2)), d.vote(table.sum(1))]).ravel()
    denom = keep[::2] * keep[1::2] + mass[::2, None] * mass[1::2, None]
    post = (keep[::2] * keep[1::2] / denom).repeat(2, axis=0)
    check = post * fixed + (1 - post) * blind
    margin = np.empty_like(check)
    margin[::2] = table.sum(2)
    margin[1::2] = table.sum(1)
    err = float(abs(check - margin).max())
    assert err < 2e-12
    return (
        {
            "memory": vote,
            "single": individual,
            "independent": d.vote(d.norm(old + new)),
            "fixed": d.vote(fixed),
            "blind": d.vote(blind),
            "average": d.vote(0.5 * (fixed + blind)),
        },
        err,
        post[::2, 0],
    )


def trial(seed, k, trained, n=2048):
    kind, base, m = trained
    rng = np.random.default_rng(seed)
    size = d.SIZE[k % 4]
    t = c.Session(rng, n, 0)
    w = d.World(rng, n, size, d.law(5))
    schema = i.Schema(rng, w, False)
    reset = rng.integers(2, size=2 * n) if k >= 4 else rng.integers(2, size=n).repeat(2)
    names = i.perm(rng, 2 * n, size)

    def apply(v):
        return np.where(reset, i.gather(names, v), v)

    w.x = w.x._replace(left=apply(w.x.left), right=apply(w.x.right))
    w.answer = apply(w.answer)
    order = schema.walk()
    assert schema.calls == 2 * n * (size - 1)
    log = w.record()
    cp = c.posterior(kind.rate, t.past.run("flip"))
    u = c.u(t, kind, cp)
    inv = order.argsort(1)
    aligned = q.Log(
        log.mode,
        i.gather(inv, log.left),
        i.gather(inv, log.right),
        log.side,
        i.gather(inv, log.request),
        i.gather(inv, log.reply),
    )
    x = w.x._replace(left=i.gather(inv, w.x.left), right=i.gather(inv, w.x.right))
    p = e.belief(base, e.kernel(base, size), x, aligned)
    vals = d.rows(e.kernel(m, size), x)
    pred, err, post = decide(w.x, inv, m, vals, p, u)
    pred["remove"] = decide(w.x, inv, m, vals, np.full_like(p, 0.5), u)[0]["memory"]
    assert w.calls == 16 * n and t.past.calls == 16 * n
    return a.report(
        t.target(w),
        t._type,
        pred,
        error=err,
        tied=int((post == 0).sum()),
        changed=int((pred["memory"] != pred["independent"]).sum()),
        conflict=int((pred["memory"] != pred["single"]).sum()),
    )


def batch(seed):
    kind = c.fit(seed)
    base, m, _ = f.train(seed, 1)
    return [kind.rate, [trial(seed + 100 * k, k, (kind, base, m)) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
