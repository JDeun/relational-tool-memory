"""Use resolved outcomes as control variates. No missing probe is executed."""

import json

import numpy as np
import rtm_repair_memodaydory_stormfinch as s

c, d, w = s.c, s.d, s.w
SEEDS = range(68301001, 68301009)


def gaps(m, o, record, actual, confirmed):
    a, pr, y = record
    p, l = d.decode(m, o)
    x, q = s.features(o, p, l)
    # Predict for either possible response, with no access to its realization.
    j = p["avg"]
    v = j / j.sum(3, keepdims=True)
    forecast = d.raw(v, l).round(12).argmax(3)
    good = (forecast == actual[:, None, None]).astype(float)
    equal = good[:, :, 0] == good[:, :, 1]
    known = np.where(equal, good[:, :, 0], q)
    freq = m[0][1][d.strata(o)]
    probs = np.take_along_axis(freq, confirmed[:, None, None, None], 3)[:, :, :, 0]
    mu = (probs * good).sum(2)
    i = np.arange(len(a))
    r = good[i, a, y]

    def diff(h):
        return h[:, 1] - h[:, 0] + (2 * a - 1) * (r - h[i, a]) / pr

    values = {
        "plain": diff(q),
        "known": diff(known),
        "conditional": diff(mu),
        "model": mu[:, 1] - mu[:, 0],
    }
    return x, q, values, equal


def prepare(rng, m, n=1024, eps=0.1):
    o, z = w.pool(rng, n)
    rec = w.log(o, z, rng.random(len(o.x)), eps)
    x, q, v, equal = gaps(
        m, o, rec, w.fire(o, z) @ np.array([2, 1]), z.change @ np.array([2, 1])
    )
    return o, x, q, v, equal


def baseline(x, q, v):
    return {k: c.ridge(x, y - (q[:, 1] - q[:, 0]), 128) for k, y in v.items()}


def policies(b, o, p, l):
    x, q = s.features(o, p, l)
    a = d.plans(p, l)
    for k, beta in b.items():
        a[k] = d.choose(np.column_stack([q[:, 0], q[:, 1] + x @ beta]))
    return a


def trial(seed):
    rng = np.random.default_rng(seed)
    o, z = w.pool(rng, 1024)
    u = rng.random(len(o.x))
    obs, state = w.pool(rng, 1024)
    coin = rng.random(len(obs.x))
    systems = []
    stats = []
    for e in w.EPS[:3]:
        m = d.fit(o, z, w.log(o, z, u, e))
        rec = w.log(obs, state, coin, e)
        x, q, v, eq = gaps(
            m,
            obs,
            rec,
            w.fire(obs, state) @ np.array([2, 1]),
            state.change @ np.array([2, 1]),
        )
        check = s.logged(m, obs, state, rec)
        assert np.allclose(v["plain"], q[:, 1] - q[:, 0] + s.target(check))
        systems.append((m, baseline(x, q, v)))
        stats.append(
            {
                "known": int(eq.sum()),
                "var": {k: round(float(t.var()), 9) for k, t in v.items()},
            }
        )

    def evaluate(i):
        view, dev = w.panel(rng, i, 128)
        out = []
        for m, b in systems:
            p, l = d.decode(m, view)
            actions = policies(b, view, p, l)
            out.append(d.score(view, dev, actions, d.observe(view, dev, p, l, actions)))
        return out

    return {"stats": stats, "env": [evaluate(i) for i in range(4)]}


def study(seeds=SEEDS):
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
