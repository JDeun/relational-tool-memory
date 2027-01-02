"""Compare decisions with exactly the same randomized check and response."""

import json

import numpy as np
import rtm_repair_memodaydory_shorepinehawk as e
from rtm_repair_memodaydory_shorepinehawk import a, d

SEEDS = range(169701001, 169701005)


def recent(w, coef):
    r = a.a.mean(w.z.recent.sum(0), w.z.v)
    cue = 2 * w.z.q - 1
    z = np.stack([np.zeros_like(r), r, cue])
    cc = np.stack([np.zeros_like(r), np.ones_like(r), r * cue])
    alpha, delta = coef[:, :, None]
    return w.d * r, (alpha + delta * w.d) * z, (alpha * w.d + delta) * cc


def choose(seed, w):
    k = np.random.default_rng(seed + 2000).integers(3, size=len(w.u))
    return np.where(w.u > 0.5, k, 3)


def trial(seed, k, coef, simple, n=2048):
    job = d.Joint(seed, k, n)
    w = job.observe()
    act = choose(seed, w)
    y = job.ask(act)
    assert np.array_equal(y != 0, w.u > 0.5)
    x = job.reveal()
    m = d.channels(w, coef)
    v = e.expanded(w, coef)
    err = max(float(abs(p - q).max()) for p, q in zip(m, v))
    rows = {
        "memory": m,
        "direct": v,
        "independent": d.channels(w, coef, True),
        "known": d.channels(w),
        "reverse": d.channels(w, coef * np.array([[1], [-1]])),
        "constant": d.channels(w, simple),
        "recent": recent(w, coef),
        "erase": d.channels(w._replace(z=a.c.r.erase(w.z)), coef),
    }
    pred = {key: d.predict(w, row, act, y, x) for key, row in rows.items()}
    pred["none"] = a.decide(w, x, a.e.stats(w.z)[0])
    info = {
        "route": a.counts(act),
        "difference": [
            int(((act == j) & (pred["memory"] != pred["independent"])).sum())
            for j in range(4)
        ],
    }
    return job.score(pred, err, info)


def batch(seed):
    coef, simple, stat = e.train(seed)
    return [stat, [trial(seed + 100 * k, k, coef, simple) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
