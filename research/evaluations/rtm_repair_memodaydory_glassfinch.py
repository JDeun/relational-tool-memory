"""Learn a constant comparator on the same sources as the regime filter."""

import json

import numpy as np
import rtm_repair_memodaydory_alpineheron as motion

g, base = motion.g, motion.base
b, z, c = g.b, g.z, g.c
SEEDS = range(116101001, 116101005)
RATES = (0.035, 0.105, 0.185, 0.265)
SINGLE = (
    (0, 8, 2),
    (1, 3, 17),
    (22, 7, 5),
    (6, 22, 18),
    (11, 13, 14),
    (8, 17, 19),
    (20, 22, 2),
    (9, 5, 21),
    (13, 14, 22),
    (15, 16, 0),
    (4, 1, 20),
    (22, 12, 10),
)
DOUBLE = tuple((23 + i, 23 + (i + 5) % 12, 23 + (i + 9) % 12) for i in range(12))
NAMES = ("one", "quarter", "mean", "fitted", "adaptive", "none")


def paths(reverse):
    return DOUBLE if reverse else SINGLE


def sample(net, k, wires, rng, u, v, w, rate):
    old, rows = base.stream(rng, net, k, wires, u, v, rate)
    if w != v:
        rows[2] = motion.extra(rng, net, k, wires, w, rate)
    return old, np.vstack([a[-1] for a in rows]), rows


def trainset(net, k, wires, rng, reverse, rate):
    train = base.disjoint(rng, wires)
    pool = np.arange(23) if reverse else np.arange(23, 35)
    data = []
    for j in range(24):
        u, v, w = rng.choice(pool, 3, replace=False)
        data.append(sample(net, k, train, rng, u, v, w if j % 2 else v, rate))
    return data


def scan(params):
    return motion.scan if params["redraw"] else g.scan


def sequence(ratio, h=0.5):
    vals = []
    for r in ratio:
        vals.append(h)
        h = 0.05 + 0.9 * h * r / (1 - h + h * r)
    return np.array(vals), float(h)


def advance(state, like, par):
    s, h = state
    e = par["eps"]
    p, nexts, _ = scan(par)(s, like, par["pair"], e)
    ratio = e + (1 - e) * 16 * (p * like).sum(1)
    mass, new = sequence(ratio, h)
    return p, mass, (nexts, new), ratio


def start(old, par):
    return g.reset(base.initial(old, par["eps"]), 35), 0.5


def optimal(ratios):
    d = ratios - 1
    if d.sum() <= 0:
        return 0.0
    if (d / (1 + d)).sum() >= 0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(48):
        mid = (lo + hi) * 0.5
        if (d / (1 + mid * d)).sum() > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) * 0.5


def fit(data, redraw):
    if redraw:
        p = motion.pick(data, motion.old.GRID, motion.costs)
    else:
        p = motion.pick(data, base.GRID, lambda x, t: base.costs(x, t, True))
    p["redraw"] = redraw
    seq = [advance(start(old, p), like, p) for old, like, _ in data]
    p.update(
        mean=float(np.mean([a[1] for a in seq])),
        fitted=optimal(np.concatenate([a[3] for a in seq])),
    )
    return p


def trust(par, mass, name):
    if name == "adaptive":
        return mass
    return np.full_like(
        mass,
        {
            "one": 1.0,
            "quarter": 0.25,
            "mean": par["mean"],
            "fitted": par["fitted"],
            "none": 0.0,
        }[name],
    )


def mix(p, h):
    out = p * h[:, None]
    out[:, 22] += 1 - h
    return out


def grade(net, k, batch, p, h, e):
    dev, obs, _, log, _ = batch
    tab = (1 - e) * g.fit.t.tables(k, mix(p, h) @ g.P, obs) + e / 16
    value = c.take(b.decode(net, log, tab).round(12), dev.task)
    truth, side, seen = c.query(dev, dev.task)
    ok = c.infer(value, side, seen) == truth
    return np.array([ok[:, :, 0].sum(), ok[:, :, 1].sum(), ok.all(-1).sum()])


def test(net, k, data, params):
    out = []
    for old, like, batches in data:
        p, mass, _, ratio = advance(start(old, params), like, params)
        scores = []
        for name in NAMES:
            h = trust(params, mass, name)
            total = np.zeros(3, dtype=int)
            for j, batch in enumerate(batches):
                sl = slice(16 * j, 16 * j + 16)
                total += grade(net, k, batch, p[sl], h[sl], params["eps"])
            scores.append([float(-np.log1p(h * (ratio - 1)).sum()), *total.tolist()])
        out.append(scores)
    return out


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    net, rho = g.train(rng)
    k = g.f.kernel(rho)
    out = []
    for rev in (False, True):
        wires = g.links(rng)
        data = trainset(net, k, wires, rng, rev, rate)
        params = [fit(data, j) for j in (False, True)]
        held = [sample(net, k, wires, rng, *t, rate) for t in paths(rev)]
        out.extend({"params": p, "rows": test(net, k, held, p)} for p in params)
    return out


def study(seeds=SEEDS):
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
