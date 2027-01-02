"""Certify sparse routing for ten possible direction and name pairs."""

import json

import numpy as np
import rtm_repair_memodaydory_embercoasttern as h
import rtm_repair_memodaydory_thistlevalleykite as e
from rtm_repair_memodaydory_embercoasttern import a, g, s, t

SEEDS = range(184701001, 184701005)
SIZES = (18, 30, 50, 70)
WIDTH = (56, 112, 192, 288)


def graph(seed, k, flat=0.10):
    return h.graph(seed, k, SIZES, WIDTH, flat=flat)


def job(seed, k, n):
    return h.job(seed, k, n, SIZES)


def shortlist(R):
    ix = np.argpartition(-R, 2, axis=2)[:, :, :3]
    tail = np.take_along_axis(R, ix[:, :, 2:], axis=2)[:, :, 0]
    b = R.max(2).min() / 10
    return ix[:, :, :2], tail, (b - tail.max()) / (1 + b) > (R.shape[2] + 1) * 1e-12


def prepare(v, op, R, individual=False):
    top, tail, cert = shortlist(R)
    pub = g.public(v)
    ids = np.column_stack(
        [
            pub,
            top[0, v.labels].reshape(len(pub), -1),
            top[1, v.labels].reshape(len(pub), -1),
        ]
    )
    tool = e.inputs(v, op)
    mass = tool.sum(2)
    slots = np.empty((2, *ids.shape))
    for j in (0, 1):
        slots[j] = np.einsum(
            "ik,ikm->im", tool[j], R[j, v.labels[:, :, None], ids[:, None, :]]
        )
    slots *= v.u[:, None]
    slots += (1 - v.u)[:, None] * mass[:, :, None] * (ids == pub[:, None])
    if cert and not individual:
        return ids, slots, mass
    missing = (tool * tail[:, v.labels]).sum(2) * v.u
    return ids, slots, mass, missing, tool


def dot(v, tool, weights, R):
    p = np.zeros((2, len(v.u), R.shape[1]))
    for j in (0, 1):
        np.put_along_axis(p[j], v.labels, tool[j] * weights[j][:, None], axis=1)
    out = (p @ R).sum(0) * v.u[:, None]
    out[np.arange(len(v.u)), g.public(v)] += (1 - v.u) * p.sum((0, 2))
    return out


def read(cache, weights, v, R):
    ids, slots, mass = cache[:3]
    den = a.c.mix(mass[:, :, None], weights)[:, 0]
    p = a.c.mix(slots, weights) / den[:, None]
    out = a.g.winner(ids, p)
    if len(cache) == 3:
        return out, np.zeros(len(out), bool)
    missing, tool = cache[3:]
    bound = a.c.mix(missing[:, :, None], weights)[:, 0] / den
    safe = p.max(1) - bound > (R.shape[2] + 1) * 1e-12
    mask = np.repeat(~safe.reshape(-1, 2).all(1), 2)
    if mask.any():
        out[mask] = g.vote(
            dot(e.subset(v, mask), tool[:, mask], [w[mask] for w in weights], R)
        )
    return out, mask


def trial(seed, k, trained, n=256):
    R, law = graph(seed, k, (0.10, 0.90, 1.0, 0.10)[k // 2])
    task = job(seed, k, n)
    st = s.start(task, trained)
    ctx, v, r = s.finish(task, trained, st, st[-1])
    pred, err = h.evaluate(ctx, v, r, trained, R)
    rev = t.state(ctx, trained, t.edit(ctx[0]))
    cache = prepare(v, trained[1][2], R)
    masks = []
    for weights, key in ((r, "memory"), (rev, "after"), (r, "memory"), (rev, "after")):
        out, mask = read(cache, weights, v, R)
        np.testing.assert_array_equal(out, pred[key])
        masks.append(int(mask.sum()))
    pred["short"] = read(cache, r, v, R)[0]
    return h.report(
        task,
        seed,
        law,
        pred,
        err,
        {"route": a.a.counts(ctx[1]), "fallback": masks, "fail": [int(len(cache) > 3)]},
    )


def batch(seed):
    trained = a.c.fit(seed)
    return [list(WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
