"""Bound the omitted route using a shortlist and a tail cap."""

import json

import numpy as np
import rtm_repair_memodaydory_brightfirwren as shift
import rtm_repair_memodaydory_frostedelmgull as net
import rtm_repair_memodaydory_pineduskfinch as m
from rtm_repair_memodaydory_pineduskfinch import a, d, g, t

SEEDS = range(194701001, 194701005)


def prepare(v, S, block):
    x, nets, den = net.setup(v, block)
    top, tail, _ = d.shortlist(S)
    pub = g.public(v)
    ids = np.column_stack(
        [
            pub,
            top[0, v.labels].reshape(len(pub), -1),
            top[1, v.labels].reshape(len(pub), -1),
        ]
    )
    support = S[:, v.labels[:, :, None], ids[:, None, :]]
    return x, nets, den, ids, support, tail[:, v.labels]


def activate(state, side, mask):
    x, nets = state[:2]
    out = np.zeros((len(x), 5))
    for j, (gate, up, down) in enumerate(nets):
        ix = mask & (side == j)
        if not ix.any():
            continue
        z = np.maximum(net.activate(x[ix], gate, up) @ down, 0.0)
        z[z.sum(1) == 0] = 1.0
        out[ix] = z / z.sum(1, keepdims=True)
    return out


def pair(ok):
    return np.repeat(ok.reshape(-1, 2).all(1), 2)


def first(state, v, wt):
    _x, _nets, den, ids, support, tail = state
    mass = den * np.asarray(wt)
    prob = mass / mass.sum(0)
    lead = prob.argmax(0)
    r = np.arange(len(lead))
    z = activate(state, lead, np.ones(len(lead), bool))
    val = z * (prob[lead, r] * v.u)[:, None]
    current = np.einsum("ij,ijk->ik", val, support[lead, r])
    current += (1.0 - v.u)[:, None] * (ids == ids[:, :1])
    upper = (val * tail[lead, r]).sum(1)
    return lead, val, current, upper, v.u * prob[1 - lead, r]


def certify(ids, val, upper, other, tail, missing, width):
    row = np.arange(len(ids))
    pick = val.argmax(1)
    col = ids[row, pick]
    runner = val + missing[:, None] * other.max(1)
    runner[ids == col[:, None]] = -np.inf
    cap = np.maximum(runner.max(1), upper + missing * tail.max(1))
    return col, pair(val[row, pick] - cap > (width + 1) * 2.0e-12)


def forward(state, v, S, wt, force=False):
    x, _nets, _den, ids, support, tail = state
    lead, z, val, upper, miss = first(state, v, wt)
    r = np.arange(len(x))
    other = 1 - lead
    alt = support[other, r]
    rem = tail[other, r]
    ans, done = certify(ids, val, upper, alt, rem, miss, S.shape[-1])
    approx = ans.copy()
    if force:
        done[:] = False
    todo = ~done
    b = activate(state, other, todo) * miss[:, None]
    if todo.any():
        val[todo] += np.einsum("ij,ijk->ik", b[todo], alt[todo])
        upper[todo] += (b[todo] * rem[todo]).sum(1)
        ans[todo] = a.g.winner(ids[todo], val[todo])
    wide = todo & ~pair(val.max(1) - upper > (S.shape[-1] + 1) * 2.0e-12)
    if wide.any():
        block = np.empty((2, len(x), 5))
        block[lead, r] = z
        block[other, r] = b
        vv = d.e.subset(v, wide)
        scores = sum(
            (block[:, wide, j, None] * S[:, vv.labels[:, j]]).sum(0) for j in range(5)
        )
        scores[np.arange(len(vv.u)), g.public(vv)] += 1.0 - vv.u
        ans[wide] = g.vote(scores)
    return ans, done, approx, lead, wide


def inspect(seed, k, trained, w, v, coef, act, y, S, pred, ctx, req):
    op = trained[1][2]
    bank = prepare(v, S, net.fit(seed, op, factor=True))
    states = []
    for flip in (False, True, False, True):
        wt = m.weights(t.edit(w) if flip else w, coef, act, y)
        ans, done, approx, lead, wide = forward(bank, v, S, wt)
        np.testing.assert_array_equal(ans, pred["after" if flip else "memory"])
        states.append((ans, done, approx, lead, wide))
    for x, y0 in zip(states[:2], states[2:]):
        for u, r in zip(x, y0):
            np.testing.assert_array_equal(u, r)
    ans, done, approx, lead, wide = states[0]
    pred.update(sparse=ans, unchecked=approx)
    return {
        "routing": [
            int((b & req).sum())
            for b in (
                done,
                states[1][1],
                lead != states[1][3],
                ans != approx,
                wide,
                states[1][4],
            )
        ]
    }


def trial(seed, k, trained, n=256):
    return m.trial(seed, k, trained, n, diagnostic=inspect, builder=shift.build)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
