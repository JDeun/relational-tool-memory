"""Use only previously chosen actions to forecast the value of a cue."""

import json

import numpy as np
import rtm_repair_memodaydory_frostwarbler as f

p, d, c = f.p, f.d, f.c
SEEDS = range(88301001, 88301017)
PATHS = tuple((i, i) for i in range(6)) + ((0, 2), (1, 0), (2, 1), (4, 5))
START = np.ones(81) / 81
E = np.eye(81)


def ledger(rng, a, b, n=48):
    cut = int(rng.integers(8, n - 7))
    relation = np.where((np.arange(n) < cut)[:, None], a, b)
    dev, g = f.draw(rng, n, relation)
    return f.log(dev), g, cut


def posterior(m, r):
    a = d.posterior(m, r.hist)
    return a, d.read(m, a, r[1:])


def rows(m, k, r, g):
    a, b = posterior(m, r)
    return f.evidence(a, g, k), f.evidence(b, g, k)


def unit(a):
    return a / a.sum()


def change(x, hazard=1 / 32, initial=START):
    w = initial
    for i, row in enumerate(x):
        if i:
            w = (1 - hazard) * w + hazard * initial
        w = unit(w * row)
    return w


def one(q):
    return E[int((q + 1) @ np.array([27, 9, 3, 1]))]


def policies(pre, full):
    w = change(full)
    return {
        "ignore": E[40],
        "align": E[80],
        "invert": E[0],
        "all": change(full, 0),
        "recent": change(full[-12:], 0),
        "joint": w,
        "hard": E[w.argmax()],
        "passive": change(pre),
        "probe": change(full / pre),
    }


def predict(m, k, r, g, weights):
    t = posterior(m, r)[1]
    z = f.score(t, g, k, np.stack(list(weights.values())), m)
    return dict(zip(weights, z, strict=True))


def grade(v, scores, ref="ignore"):
    q = v.task
    counts = c.grade(v, q, scores, ref)
    truth, side, y = c.query(v, q)
    good = {
        a: (c.infer(c.take(val, q), side, y) == truth).all(-1)
        for a, val in scores.items()
    }
    for a, x in good.items():
        counts[a] += [
            int((mask & (q == j)).sum())
            for mask in (x & ~good[ref], good[ref] & ~x)
            for j in range(3)
        ]
        assert (
            sum(counts[a][8:11]) == counts[a][3] and sum(counts[a][11:]) == counts[a][4]
        )
    return counts


def evaluate(rng, m, k, a, b, n=192):
    rec, g, cut = ledger(rng, a, b)
    w = policies(*rows(m, k, rec, g))
    w["oracle"] = one(b)
    dev, obs = f.draw(rng, n, b)
    v = predict(m, k, f.log(dev), obs, w)
    return {
        "scores": grade(dev, v),
        "cut": cut,
        "belief": np.round(w["joint"] @ f.R, 5).tolist(),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    m, rho = f.train(rng)
    k = f.kernel(rho)
    links = f.links(rng)
    return [evaluate(rng, m, k, links[i], links[j]) for i, j in PATHS]


def report(out, seeds, key="joint", n=192, draws=20000):
    names = out[0][0]["scores"]
    ix = np.random.default_rng(seeds[0] + 40000).integers(
        len(seeds), size=(draws, len(seeds))
    )

    def table(name):
        return np.array([[t["scores"][name] for t in s] for s in out])

    x = table(key)
    stats = {}
    for name in names:
        b = table(name)
        delta = x - b
        per = delta.sum(0)[:, :3]
        dif = delta[:, :, 2].sum(1) / (4 * n * len(per)) * 100
        stats[name] = {
            "hits": b.sum((0, 1)).tolist(),
            "gain": per.sum(0).tolist(),
            "env": per[:, 2].tolist(),
            "minimum": (per.sum(0) - per).min(0).tolist(),
            "lower": float(np.quantile(dif[ix].mean(1), 0.05)),
        }
    return {"rows": out, "stats": stats}


def study(seeds=SEEDS):
    return report([trial(s) for s in seeds], seeds)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
