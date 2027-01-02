"""Rebuild omitted version weights only when an audit asks for them."""

import json

import numpy as np
import rtm_repair_memodaydory_ashbayowl as layer
from rtm_repair_memodaydory_hazelwindmartin import a, c, e, f, g, h

SEEDS = range(177501001, 177501005)


def pack(labels):
    if not (len(labels) and labels.min() >= 0 and labels.max() < 255):
        raise ValueError("label outside byte range")
    return labels.astype(np.uint8)


def compact(v, parts, w, coef, idx, y):
    return pack(v.labels), layer.compile_positions(
        parts, layer.src.coefficients(w, coef, idx, y)
    )


def verify(cache, ctx, coef, idx, y, parts, full):
    names, params = cache
    o = layer.src.updated(ctx, ctx.z.old.sum(0))
    raw = layer.update(params, o)
    alt = h.explicit(ctx, coef, "memory", idx, y)
    rebuilt = c.weights(h.channel(ctx, coef, "memory"), idx, y)
    ref = c.mix(full, alt)
    dense = c.mix(parts, rebuilt)
    pred = f.vote(names, raw)
    out = g.wide(full, alt)
    direct = f.vote(names, params[0] + o[:, None] * params[1])
    np.testing.assert_array_equal(pred, out)
    np.testing.assert_array_equal(pred, direct)
    np.testing.assert_array_equal(pred, f.vote(names, dense))
    error = max(
        float(np.abs(x).max())
        for x in (
            raw - dense,
            raw - np.take_along_axis(ref, names, 1),
            np.asarray(rebuilt) - alt,
        )
    )
    return (o, np.asarray(rebuilt), raw, pred, out, direct), error


def trial(seed, k, trained, n=2048):
    coef, model = trained
    w, u, _, act, y, x = g.s.observe(g.job(seed, k, n), model[0])
    idx = np.minimum(act, 2)
    v = f.view(x, model, u)
    parts = f.channels(v, model[2])
    cache = compact(v, parts, w, coef, idx, y)
    full = e.channels(x, model, 1)
    states = []
    error = 0.0
    for ctx in layer.src.revisions(w):
        z, err = verify(cache, ctx, coef, idx, y, parts, full)
        error = max(error, err)
        states.append(z)
    for before, after in zip(states[:2], states[2:]):
        for left, right in zip(before, after):
            np.testing.assert_array_equal(left, right)
    rows = c.controls(w, idx, y, coef)
    rows["recent"] = c.weights(h.channel(w, coef, "recent"), idx, y)
    pred = {k: f.vote(cache[0], c.mix(parts, r)) for k, r in rows.items()}
    first = states[0]
    pred.update(
        memory=first[3],
        direct=first[4],
        sparse=first[5],
        dense=f.vote(cache[0], c.mix(parts, first[1])),
        corrected=states[1][3],
    )
    diff = first[3] != states[1][3]
    cost = [
        h.storage(cache),
        h.storage((cache[0], parts)),
        h.storage((cache, layer.src.coefficients(w, coef, idx, y))),
    ]
    return c.report(
        x,
        pred,
        error,
        {
            "route": a.counts(act),
            "edits": [int(diff.sum()), int(diff.reshape(-1, 2).any(1).sum())],
            "bytes": cost,
        },
    )


def batch(seed):
    trained = c.fit(seed)
    return [0, [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
