"""Invalidate only records linked to an edited observation."""

import json

import numpy as np
import rtm_repair_memodaydory_cloudhillauk as m
from rtm_repair_memodaydory_cloudhillauk import a, d, g, h, net

SEEDS = range(191701001, 191701005)


def pairs(mask):
    return np.repeat(mask.reshape(-1, 2).any(1), 2)


def restrict(w, mask):
    x, y, u, v, q = w.z
    return w._replace(
        z=type(w.z)(x[:, mask], y[:, mask], u[mask], v[mask], q[mask]), d=w.d[mask]
    )


def part(bank, mask):
    return (bank[0][mask], *(x[:, mask] for x in bank[1:]))


def perturb(w, mask):
    old = w.z.old.copy()
    old[2, mask] *= -1
    return w._replace(z=w.z._replace(old=old))


def edit(seed, n, count):
    sel = np.zeros(n, bool)
    sel[np.random.default_rng(seed + 25000).choice(n, count, replace=False)] = True
    return sel


def inspect(seed, k, trained, w, v, coef, act, y, S, pred, ctx, req):
    op = trained[1][2]
    bank = m.cache(v, m.tools(net.setup(v, net.fit(seed, op, factor=True))), S)
    paths = h.project(v, op, S)
    orig = m.weights(w, coef, act, y)
    totals = []
    n = len(v.u)
    for count in (1, max(1, n // 32), n):
        mark = edit(seed, n, count)
        mask = pairs(mark)
        cur = orig.copy()
        ans = pred["memory"].copy()
        for flip in (True, False, True):
            rec = perturb(w, mark) if flip else w
            cur[:, mark] = m.weights(
                restrict(rec, mark), coef[:, :, mark], act[mark], y[mark]
            )
            ans[mask] = d.read(part(bank, mask), cur[:, mask], d.e.subset(v, mask), S)[
                0
            ]
            full = m.weights(rec, coef, act, y)
            np.testing.assert_array_equal(cur, full)
            np.testing.assert_array_equal(ans, g.vote(a.c.mix(paths, full)))
        totals.extend(
            [
                count,
                int(mask.sum()),
                int((orig != cur).any(0).sum()),
                int((ans != pred["memory"]).sum()),
            ]
        )
        if count == n:
            np.testing.assert_array_equal(ans, pred["after"])
    return {"invalidate": totals}


def trial(seed, k, trained, n=256):
    return m.trial(seed, k, trained, n, diagnostic=inspect)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
