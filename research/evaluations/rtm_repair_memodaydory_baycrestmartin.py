"""Try only one learned destination before a full posterior projection."""

import json

import numpy as np
import rtm_repair_memodaydory_thistlevalleykite as e
from rtm_repair_memodaydory_thistlevalleykite import a, g, s, t

SEEDS = range(183501001, 183501005)


def prepare(v, op, R):
    ids, second = e.compile_graph(R, 1)
    return e.inputs(v, op), ids[:, 0], R.max(1), second


def read(cache, weights, v, R):
    tool, ids, first, second = cache
    z = a.c.mix(tool, weights)
    z *= v.u[:, None] / z.sum(1, keepdims=True)
    pub = g.public(v)
    top = ids[v.labels]
    idx = np.column_stack([1 - v.u, z * first[v.labels]]).argmax(1)
    out = np.column_stack([pub, top])[np.arange(len(idx)), idx]
    value = (z * R[v.labels, out[:, None]]).sum(1) + (1 - v.u) * (out == pub)
    upper = (z * np.where(top == out[:, None], second[v.labels], first[v.labels])).sum(
        1
    ) + (1 - v.u) * (out != pub)
    safe = value - upper > (R.shape[1] + 1) * 1e-12
    fallback = np.repeat(~safe.reshape(-1, 2).all(1), 2)
    if fallback.any():
        vals = e.dot(
            e.subset(v, fallback), tool[:, fallback], [x[fallback] for x in weights], R
        )
        out[fallback] = g.vote(vals)
    return out, fallback


def trial(seed, k, trained, n=512):
    R, law = g.graph(seed, k)
    ctx, v, r = s.event(seed, k, n, trained)
    pred, err, after = g.evaluate(ctx, v, r, trained, R)
    corrected = t.state(ctx, trained, t.edit(ctx[0]))
    info = {"route": a.a.counts(ctx[1])}
    pred["after"] = after
    for key in ("first",):
        cache = prepare(v, trained[1][2], R)
        counts = []
        for weights, ref in (
            (r, pred["memory"]),
            (corrected, after),
            (r, pred["memory"]),
            (corrected, after),
        ):
            out, mask = read(cache, weights, v, R)
            counts.append(int(mask.sum()))
            np.testing.assert_array_equal(out, ref)
        info[key] = counts
        pred[key] = read(cache, r, v, R)[0]
    return g.report(seed, ctx, law, pred, err, info)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(g.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
