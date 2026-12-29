"""Move the public answer boost into the next conditional routing step."""

import json

import numpy as np
import rtm_repair_memodaydory_alderharborjay as g
import rtm_repair_memodaydory_searidgefinch as q
import rtm_repair_memodaydory_tidewindheron as h
from rtm_repair_memodaydory_alderharborjay import a, c, e, f, s

SEEDS = range(174101001, 174101005)


def observe(seed, k, n, trained):
    coef, model = trained
    w, u, _, act, y, x = s.observe(g.job(seed, k, n), model[0])
    j = np.minimum(act, 2)
    parts = e.channels(x, model, 1)
    r, ref, err = c.validate(parts, w, j, y, coef)
    weights = c.controls(w, j, y, coef)
    weights["recent"] = c.weights(h.channel(w, coef, "recent"), j, y)
    weights["joint"] = r
    raw = {key: c.mix(parts, weights[key]) for key in q.KEYS}
    pub = np.where(x.x.mode, x.x.right, x.x.left)
    return (raw, u, pub), x, weights, ref, err, act


def calibrate(seed, trained, n=1024):
    samples = [observe(seed + 3000 + 100 * k, k, n, trained)[0] for k in range(8)]
    return q.tune(samples)


def adjust(v, h):
    return v._replace(u=v.u / (1 + h * (1 - v.u)))


def trial(seed, k, trained, params, n=2048):
    (raw, u, pub), x, w, ref, err, act = observe(seed, k, n, trained)
    op = trained[1][2]
    v = f.view(x, trained[1], u)
    tab = g.bank(op)
    adj = adjust(v, params[1])
    out, mask = g.route(adj, tab, w["joint"])
    base, other = g.route(adjust(v, params[3]), tab, w["independent"])
    uncal, orig = g.route(v, tab, w["joint"])
    pred = {
        "memory": out,
        "direct": g.winner(
            np.broadcast_to(np.arange(x.size), ref.shape),
            q.norm(ref, u, pub, params[1]),
        ),
        "sparse": f.vote(adj.labels, c.mix(f.channels(adj, op), w["joint"])),
        "independent": base,
        "dynamic": uncal,
        "plain": g.route(v, tab, w["independent"])[0],
    }
    np.testing.assert_array_equal(out, pred["sparse"])
    for name, key, z in (("memory", "joint", 1), ("independent", "independent", 3)):
        p = q.norm(raw[key], u, pub, params[z])
        names = np.broadcast_to(np.arange(x.size), p.shape)
        np.testing.assert_array_equal(g.winner(names, p), pred[name])
        check = f.channels(adjust(v, params[z]), op)
        alt = f.b.d.norm(c.mix(check, w[key]))
        err = max(err, float(abs(np.take_along_axis(p, v.labels, axis=1) - alt).max()))
    for name in ("erase", "reverse", "none", "recent"):
        pred[name] = g.route(adj, tab, w[name])[0]
    return c.report(
        x,
        pred,
        err,
        {
            "route": a.counts(act),
            "moved": [
                int(mask.sum()),
                int(orig.sum()),
                int(other.sum()),
                int(np.any(mask != orig, axis=0).sum()),
                int((uncal != out).sum()),
            ],
        },
    )


def batch(seed):
    trained = c.fit(seed)
    params = calibrate(seed, trained)
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
