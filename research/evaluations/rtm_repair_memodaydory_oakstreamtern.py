"""Invalidate probability and transfer edges independently."""

import json

import numpy as np
import rtm_repair_memodaydory_cloudhillauk as m
import rtm_repair_memodaydory_icewoodwren as dep
from rtm_repair_memodaydory_cloudhillauk import a, d, g, h, net

SEEDS = range(191901001, 191901005)


def inspect(seed, k, trained, w, v, coef, act, y, S, pred, ctx, req):
    op = trained[1][2]
    tool = m.tools(net.setup(v, net.fit(seed, op, factor=True)))
    wt = m.weights(w, coef, act, y)
    mark = dep.edit(seed, len(v.u), 1)
    name = int(v.labels[mark, 2][0])
    tab = S.copy()
    tab[0, name] = np.roll(tab[0, name], 1)
    alt = v._replace(u=np.where(mark, 1 - v.u, v.u))
    touched = (v.labels == name).any(1)
    totals = []
    for view, R, affected in (
        (alt, S, mark),
        (v, tab, touched),
        (alt, tab, touched | mark),
    ):
        mask = dep.pairs(affected)
        ans = pred["memory"].copy()
        for flip in (True, False, True):
            curr, Q = (view, R) if flip else (v, S)
            loc = d.e.subset(curr, mask)
            bank = m.cache(loc, tool[:, mask], Q, True)
            ans[mask] = d.read(bank, wt[:, mask], loc, Q)[0]
            full = g.vote(a.c.mix(h.project(curr, op, Q, True), wt))
            np.testing.assert_array_equal(ans, full)
        totals.extend(
            [int(affected.sum()), int(mask.sum()), int((ans != pred["memory"]).sum())]
        )
    return {"edges": totals}


def trial(seed, k, trained, n=256):
    return m.trial(seed, k, trained, n, diagnostic=inspect)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
