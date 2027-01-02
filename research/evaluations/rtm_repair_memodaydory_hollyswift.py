"""Link an inferred change on two anchors to raw outputs on unused conditions."""

import json

import numpy as np
import rtm_repair_memodaydory_tideowl as t

c = t.c
g = c.g
SEEDS = range(66001001, 66001005)


def family(o):
    return ((o.targets % 2) != (o.x[:, :1] % 2)).astype(int)


def features(o):
    p = g.infer(o)
    return np.stack(
        (p["linear"], p["quad"], p["five"], p["constant"], np.ones_like(p["linear"])), 2
    )


def fit_link(rng, n=1024):
    o, z = c.pool(rng, n)
    state = c.resolved(o, z)
    f = family(o)
    change = np.take_along_axis(c.BITS[state], f, axis=1)
    x = features(o)
    y = g.target(o, z) * 2.0 - 1
    w = []
    for j in range(2):
        row = []
        for v in range(2):
            mask = (f == j) & (change == v)
            row.append(c.ridge(x[mask], y[mask], 8))
        w.append(row)
    return np.array(w), c.ridge(
        x.reshape(-1, x.shape[2]), (y * (1 - 2 * change)).ravel(), 8
    )


def links(o, params):
    x = features(o)
    f = family(o)
    v = c.BITS[:, f].transpose(1, 0, 2)
    w, a = params
    y = np.einsum("bni,bkni->bkn", x, w[f[:, None], v])
    z = (x @ a)[:, None] * (1 - 2 * v)

    def joint(h):
        p = ((h + 1) / 2).clip(0.01, 0.99)
        return np.where(
            c.BITS[None, None], p[:, :, None, :], 1 - p[:, :, None, :]
        ).prod(3)

    p, q = joint(y), joint(z)
    return {"free": p, "flip": q, "blend": (p + q) / 2}


def fit(rng, n=1024):
    m = c.fit(rng, n)
    return m, t.gates(m, rng, n), fit_link(rng, n)


def read(system, o, key):
    m, gates, _ = system
    if key in gates:
        return t.read(m, o.events, gates[key])
    return t.read(m, o.events, force=np.full(len(o.x), int(key)))


def blend(link, p):
    return np.einsum("bki,bk->bi", link, p)


def sample(system, rng, e, b=256):
    o, z = g.panel(rng, e, b)
    mapping = links(o, system[2])
    trials = {}
    for key in ("1", "2", "4", "8", "model", "corrected"):
        used, j = read(system, o, key)
        ref = j.sum(2).mean(1)
        trials[key] = (used, ref, c.act(o, z, j))
        if key == "2":
            for i in (0, 1):
                trials["ab"[i]] = (used, ref, c.act(o, z, j, i))
            trials["none"] = (used, ref, (np.zeros(b, int), None, ref))
    raw = g.target(o, z) @ np.array([2, 1])
    mask = c.resolved(o, z)
    out = {}
    for key, (used, ref, (a, _, p)) in trials.items():
        changes = int((c.decide(p)[:, 2] == mask).sum())
        for name, v in mapping.items():
            result = c.scores(blend(v, p), blend(v, ref), a, raw)
            out[key + "_" + name] = result + [int(used.sum()), changes]
    return out


def trial(seed):
    rng = np.random.default_rng(seed)
    system = fit(rng)
    return [sample(system, rng, e) for e in range(4)]


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
