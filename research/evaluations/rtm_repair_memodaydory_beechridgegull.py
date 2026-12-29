"""Separate the public decision from nonpublic ranking under matched calibration."""

import json

import numpy as np
import rtm_repair_memodaydory_onyxbridgejay as j

SEEDS = range(174901001, 174901005)


def rank(p, pub, base):
    names = np.broadcast_to(np.arange(p.shape[1]), p.shape)
    chosen = j.g.winner(names, p)
    alt = np.where(names == pub[:, None], -1.0, p)
    best = alt.max(1, keepdims=True)
    other = (alt >= best - 1e-12).argmax(1)
    fallback = np.where(best.ravel() > 0, other, base)
    return chosen, np.where(chosen == pub, fallback, chosen)


def gate(pub, base, other):
    return np.where(base == pub, pub, other)


def decompose(a, b, pub):
    return [
        (a == pub) & (b != pub),
        (a != pub) & (b == pub),
        (a != pub) & (b != pub) & (a != b),
    ]


def trial(seed, k, trained, params, n=2048):
    (raw, u, pub), x, w, ref, err, act = j.observe(seed, k, n, trained)
    p = j.q.norm(raw["independent"], u, pub, params[3])
    pi = j.q.norm(raw["joint"], u, pub, params[1])
    labels = np.broadcast_to(np.arange(x.size), p.shape)
    a = j.g.winner(labels, p)
    b, br = rank(pi, pub, a)
    _, ar = rank(p, pub, b)

    def protect(val):
        return gate(pub, a, rank(j.q.norm(val, u, pub, params[1]), pub, a)[1])

    pred = {
        "memory": gate(pub, a, br),
        "independent": a,
        "joint": b,
        "cross": gate(pub, b, ar),
        "direct": protect(ref),
    }
    masks = decompose(a, b, pub)
    partial = ("depart", "return", "rerank")
    for name, mask in zip(partial, masks):
        pred[name] = np.where(mask, b, a)
    parts = j.e.channels(x, trained[1], 1)
    for key in ("none", "recent", "erase", "reverse"):
        pred[key] = protect(j.c.mix(parts, w[key]))
    assert np.array_equal(a == pub, pred["memory"] == pub)
    stats = j.c.report(
        x,
        pred,
        err,
        {
            "route": j.a.counts(act),
            "split": [int(z.sum()) for z in masks] + [int((pred["memory"] != a).sum())],
        },
    )
    assert stats["groups"]["independent"][0][2:] == [0, 0]
    for t in (0, 1):
        get = lambda key, t=t: stats["scores"][key][0][t]
        assert get("joint") - get("independent") == sum(
            get(key) - get("independent") for key in partial
        )
    return stats


def batch(seed):
    trained = j.c.fit(seed)
    params = j.calibrate(seed, trained)
    return [params, [trial(seed + 100 * k, k, trained, params) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
