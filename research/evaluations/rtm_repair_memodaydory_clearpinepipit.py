"""Test a five vertex rather than independent rival cap."""

import json

import numpy as np
import rtm_repair_memodaydory_brightfirwren as shift
import rtm_repair_memodaydory_frostedelmgull as net
import rtm_repair_memodaydory_hazelbaydove as coarse
import rtm_repair_memodaydory_pineduskfinch as m
from rtm_repair_memodaydory_hazelbaydove import activate, first, pair, prepare
from rtm_repair_memodaydory_pineduskfinch import a, d, g, t

SEEDS = range(194901001, 194901005)


def certify(ids, val, upper, other, tail, missing, width):
    row = np.arange(len(ids))
    pick = val.argmax(1)
    col = ids[row, pick]
    rows = val[:, None, :] + missing[:, None, None] * other
    scores = rows[row, :, pick]
    gaps = scores[:, :, None] - rows
    gaps = np.where((ids == col[:, None])[:, None, :], np.inf, gaps)
    outside = scores - upper[:, None] - missing[:, None] * tail
    gap = np.minimum(gaps.min((1, 2)), outside.min(1))
    return col, pair(gap > (width + 1) * 2.0e-12)


def forward(state, v, S, wt, force=False):
    x, _nets, _den, ids, support, tail = state
    lead, z, val, upper, miss = first(state, v, wt)
    r = np.arange(len(x))
    other = 1 - lead
    alt = support[other, r]
    rem = tail[other, r]
    ans, done = certify(ids, val, upper, alt, rem, miss, S.shape[-1])
    _, prior = coarse.certify(ids, val, upper, alt, rem, miss, S.shape[-1])
    assert not (prior & ~done).any()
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
    return ans, done, approx, lead, wide, prior


def inspect(seed, k, trained, w, v, coef, act, y, S, pred, ctx, req):
    op = trained[1][2]
    bank = prepare(v, S, net.fit(seed, op, factor=True))
    states = []
    for flip in (False, True, False, True):
        wt = m.weights(t.edit(w) if flip else w, coef, act, y)
        ans, done, approx, lead, wide, prior = forward(bank, v, S, wt)
        np.testing.assert_array_equal(ans, pred["after" if flip else "memory"])
        states.append((ans, done, approx, lead, wide, prior))
    for x, y0 in zip(states[:2], states[2:]):
        for u, r in zip(x, y0):
            np.testing.assert_array_equal(u, r)
    ans, done, approx, lead, wide, prior = states[0]
    pred.update(sparse=ans, unchecked=approx)
    return {
        "prior": [int((prior & req).sum()), int((states[1][5] & req).sum())],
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
        ],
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
