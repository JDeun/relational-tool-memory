"""Calibrate predictive and random checks at the same expected general risk."""

import json

import numpy as np
import rtm_repair_memodaydory_clearpeakchat as j
from rtm_repair_memodaydory_quartzbankrobin import a, c, e, g, h, i

SEEDS = range(178301001, 178301005)


def samples(seed, k, n, trained):
    coef, model = trained
    raw = {}
    record = []
    for key, rule in (("joint", j.policy("memory")), ("independent", "random")):
        _, w, act, y, x, _ = j.v.observe(seed, k, n, trained, rule)
        u = e.types(x, model[0])
        pub = e.g.general(x.x)
        parts = e.channels(x, model, 1)
        r = c.weights(h.channel(w, coef, "memory"), np.minimum(act, 2), y)
        raw[key] = c.mix(parts, r)
        if not record:
            record.append((u, pub, w, act, y, x, parts))
        else:
            for p, q in zip(
                (u, pub, act == 3), (record[0][0], record[0][1], record[0][3] == 3)
            ):
                np.testing.assert_array_equal(p, q)
    return (raw, *record[0][:2]), record[0][2:]


def train(seed, trained, n=1024):
    return i.q.tune(
        [samples(seed + 3000 + k * 100, k, n, trained)[0] for k in range(8)]
    )


def trial(seed, k, trained, params, n=2048):
    (raw, u, pub), (w, act, y, x, parts) = samples(seed, k, n, trained)
    idx = np.minimum(act, 2)
    coef = trained[0]
    r, ref, err = c.validate(parts, w, idx, y, coef)
    control = c.controls(w, idx, y, coef)
    control["recent"] = c.weights(h.channel(w, coef, "recent"), idx, y)
    ind = control["independent"]
    shifted = i.shift(c.mix(parts, ind), parts, r[0] - ind[0])
    err = max(err, float(abs(shifted - ref).max()))
    names = np.broadcast_to(np.arange(x.size), ref.shape)

    def vote(v, b=params[1]):
        return g.winner(names, i.q.norm(v, u, pub, b))

    out, rand = raw["joint"], raw["independent"]
    pred = {
        "memory": vote(out),
        "random": vote(rand, params[3]),
        "same": vote(rand),
        "raw": vote(out, 0),
        "plain": vote(rand, 0),
        "output": vote(shifted),
        "direct": vote(ref),
    }
    pred.update({key: vote(c.mix(parts, v)) for key, v in control.items()})
    np.testing.assert_array_equal(pred["output"], pred["memory"])
    return c.report(
        x,
        pred,
        err,
        {
            "route": a.counts(act),
            "split": [
                int(z.sum())
                for z in i.boundary.decompose(pred["random"], pred["memory"], pub)
            ],
        },
    )


def batch(seed):
    trained = c.fit(seed)
    params = train(seed, trained)
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
