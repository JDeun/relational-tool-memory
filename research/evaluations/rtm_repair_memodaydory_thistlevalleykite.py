"""Route to the learned destination shortlist when a tail bound allows it."""

import json

import numpy as np
import rtm_repair_memodaydory_dawnheathgull as g
from rtm_repair_memodaydory_dawnheathgull import a, s, t

SEEDS = range(183101001, 183101005)


def compile_graph(R, count=2):
    order = np.argsort(-R, axis=1, kind="stable")[:, : count + 1]
    return order[:, :count].copy(), R[np.arange(len(R)), order[:, count]]


def inputs(v, op):
    return a.f.channels(v._replace(u=np.ones_like(v.u)), op)


def prepare(v, op, R, graph):
    top, tail = graph
    indices = v.labels
    pub = g.public(v)
    ids = np.column_stack([pub, top[indices].reshape(len(pub), -1)])
    tool = inputs(v, op)
    missing = (tool * tail[indices]).sum(2) * v.u
    mass = tool.sum(2)
    slots = np.zeros((2, *ids.shape))
    for j in range(5):
        slots += tool[:, :, j, None] * R[indices[:, j, None], ids]
    slots *= v.u[:, None]
    slots += (1 - v.u)[:, None] * mass[:, :, None] * (ids == pub[:, None])
    return ids, slots, mass, missing, tool


def dot(v, tool, weights, R):
    z = a.c.mix(tool, weights)
    p = np.zeros((len(z), len(R)))
    np.put_along_axis(p, v.labels, z, axis=1)
    full = (p @ R) * v.u[:, None]
    full[np.arange(len(z)), g.public(v)] += (1 - v.u) * z.sum(1)
    return full


def subset(v, ids):
    return type(v)(*(x[ids] for x in v))


def read(cache, weights, v, R):
    ids, slots, mass, missing, tool = cache
    den = a.c.mix(mass[:, :, None], weights)[:, 0]
    p = a.c.mix(slots, weights) / den[:, None]
    bound = a.c.mix(missing[:, :, None], weights)[:, 0] / den
    safe = (p.max(1) - bound) > (R.shape[1] + 1) * 1e-12
    fallback = np.repeat(~safe.reshape(-1, 2).all(1), 2)
    out = a.g.winner(ids, p)
    if fallback.any():
        vals = dot(
            subset(v, fallback), tool[:, fallback], [x[fallback] for x in weights], R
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
    for count, key in [(1, "one"), (2, "two")]:
        cache = prepare(v, trained[1][2], R, compile_graph(R, count))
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
