"""Compute parent answers and question values in the same projection."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_birchhilldove as ranked
import rtm_repair_memodaydory_bluevallelark as sensor
import rtm_repair_memodaydory_cedarisleauk as gate
from rtm_repair_memodaydory_thistlevalleykite import subset

SEEDS = range(207701001, 207701005)
reference = gate.dispatch
EPS = 1.0e-10


def aggregate(v, op, wt, width):
    pure = v._replace(u=np.ones_like(v.u))
    w = gate.model.e.factors(pure, op, wt)
    z = np.zeros((2, len(v.u), width))
    rows = np.arange(len(v.u))[:, None]
    for side in (0, 1):
        np.add.at(z[side], (rows, v.labels), w[side])
    return z


def project(rows, S, pub, second=True):
    q = rows[0] @ S[0]
    q += rows[1] @ S[1]
    i = np.arange(len(q))
    p = q[i, pub].copy()
    q[i, pub] = -np.inf
    if not second:
        return q.max(1) - p
    label = q.argmax(1)
    value = q[i, label]
    q[i, label] = -np.inf
    return p, value - p, label, value - q.max(1)


def local(v, op, wt, S, refs, prospects, price, eps):
    u = v.u
    pub = gate.g.public(v)
    z = aggregate(v, op, wt, S.shape[1])
    p, d, label, lead = project(z, S, pub)
    m = d.copy()
    unsafe = np.zeros(len(u), bool)
    for T in refs:
        margin = project(z, T, pub, False)
        unsafe |= abs(u * (1.0 + margin) - 1.0) <= eps
        m = np.minimum(m, margin)

    def value(b):
        threshold = b * (1.0 + m) - 1.0
        unsafe[:] |= abs(threshold) <= eps
        return 1.0 - b + b * p + np.where(threshold > 0, b * (d + 1.0) - 1.0, 0.0)

    base = value(u)
    mate = base[np.arange(len(base)) ^ 1]
    free = u * (m + 1.0) > 1.0
    chosen = np.where(free, label, pub)
    gap = np.where(free, np.minimum(u * lead, u * (d + 1.0) - 1.0), 1.0)
    unsafe |= (gap * mate <= eps) | (base * mate <= eps)
    gain = np.stack(
        [
            (a * value(high) + (1.0 - a) * value(low) - base) * mate
            for a, low, high in prospects
        ]
    )
    gain[:, ~free] = -1.0
    flat = (
        gain.T.reshape(len(u) // 2, 2, -1).transpose(0, 2, 1).reshape(len(u) // 2, -1)
    )
    top = flat.argmax(1)
    i = np.arange(len(top))
    best = flat[i, top]
    flat[i, top] = -np.inf
    trouble = (
        unsafe.reshape(-1, 2).any(1)
        | (abs(best - price) <= eps)
        | ((best >= price) & (best - flat.max(1) <= eps))
    )
    return chosen, top, best - price, trouble


def slice_options(opts, index):
    return [tuple(b[index] for b in values) for values in opts]


def fused(
    v, op, wt, S, refs, req, prospects, price=0.001, *, cap=256, log=None, eps=EPS
):
    assert cap % 2 == 0 and cap > 0 and np.array_equal(req[::2], req[1::2])
    pub = gate.g.public(v)
    chosen = pub.copy()
    action = np.full(len(pub), -1, int)
    gain = np.zeros(len(pub))
    ids = np.flatnonzero(req)
    fallback = blocks = 0
    for start in range(0, len(ids), cap):
        p = ids[start : start + cap]
        blocks += 1
        answer, top, profit, risky = local(
            subset(v, p), op, wt[:, p], S, refs, slice_options(prospects, p), price, eps
        )
        chosen[p] = answer
        ok = (profit > 1.0e-12) & ~risky
        take = p[2 * np.flatnonzero(ok) + top[ok] % 2]
        action[take] = top[ok] // 2
        gain[take] = profit[ok]
        if risky.any():
            sub = p[np.repeat(risky, 2)]
            fallback += len(sub) // 2
            original, j, a, s = reference(
                subset(v, sub),
                op,
                wt[:, sub],
                S,
                refs,
                np.ones(len(sub), bool),
                slice_options(prospects, sub),
                price,
            )
            chosen[sub] = original
            action[sub[j]] = a
            gain[sub[j]] = s
    if log is not None:
        log.extend([len(req) // 2, len(ids) // 2, blocks, fallback])
    selected = np.flatnonzero(action >= 0)
    return chosen, selected, action[selected], gain[selected]


def verified(log, cap=256, eps=EPS):
    def run(v, op, wt, S, refs, req, prospects, price=0.001):
        args = (v, op, wt, S, refs, req, prospects, price)
        result = fused(*args, cap=cap, log=log, eps=eps)
        old = reference(*args)
        np.testing.assert_array_equal(result[0][req], old[0][req])
        np.testing.assert_array_equal(result[1], old[1])
        np.testing.assert_array_equal(result[2], old[2])
        np.testing.assert_allclose(result[3], old[3], atol=2.0e-12, rtol=0.0)
        return result

    return run


def trial(seed, k, trained, rate, n=256, cap=256, eps=EPS):
    log = []
    with patch.object(gate, "dispatch", verified(log, cap, eps)):
        row = sensor.trial(seed, k, trained, rate, n, ranked.controller(True))
    row["info"]["fusion"] = log
    return row


def batch(seed):
    trained = gate.a.c.fit(seed + 50)
    r = sensor.learn(seed)
    return [
        list(gate.d.WIDTH),
        [trial(seed + 100 * k, k, trained, r) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
