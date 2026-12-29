"""Certify the whole learned transition bank before mixing."""

import json

import numpy as np
import rtm_repair_memodaydory_thistlevalleykite as e
from rtm_repair_memodaydory_thistlevalleykite import a, g, s, t

SEEDS = range(183301001, 183301005)


def plan(R):
    graph = e.compile_graph(R)
    b = R.max(1).min() / 5
    d = graph[1].max()
    return graph, bool((b - d) / (1 + b) > (R.shape[1] + 1) * 1e-12)


def prepare(v, op, R, cert):
    graph, ok = cert
    if not ok:
        return e.prepare(v, op, R, graph)
    pub = g.public(v)
    ids = np.column_stack([pub, graph[0][v.labels].reshape(len(pub), -1)])
    tool = e.inputs(v, op)
    mass = tool.sum(2)
    slots = np.einsum("ink,nkj->inj", tool, R[v.labels[:, :, None], ids[:, None, :]])
    slots *= v.u[:, None]
    slots += (1 - v.u)[:, None] * mass[:, :, None] * (ids == pub[:, None])
    return ids, slots, mass


def read(cache, weights, v, R):
    if len(cache) > 3:
        return e.read(cache, weights, v, R)
    ids, slots, mass = cache
    den = a.c.mix(mass[:, :, None], weights)[:, 0]
    p = a.c.mix(slots, weights) / den[:, None]
    return a.g.winner(ids, p), np.zeros(len(ids), bool)


def trial(seed, k, trained, n=512):
    R, law = g.graph(seed, k)
    ctx, v, r = s.event(seed, k, n, trained)
    pred, err, after = g.evaluate(ctx, v, r, trained, R)
    corrected = t.state(ctx, trained, t.edit(ctx[0]))
    info = {"route": a.a.counts(ctx[1])}
    pred["after"] = after
    cert = plan(R)
    info["fail"] = [int(not cert[1])]
    for key in ("graph",):
        cache = prepare(v, trained[1][2], R, cert)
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
