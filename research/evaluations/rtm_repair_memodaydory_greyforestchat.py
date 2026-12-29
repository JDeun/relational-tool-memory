"""Restrict the next projection to destinations allowed by three public decisions."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_ashspringdove as legacy
import rtm_repair_memodaydory_dawnwillowgull as b
import rtm_repair_memodaydory_junehillchat as calib
import rtm_repair_memodaydory_pineduskfinch as m
from rtm_repair_memodaydory_pineduskfinch import a, d, g, h, t

SEEDS = range(199301001, 199301005)


def factors(v, op, wt):
    tool = h.a.f.channels(v._replace(u=np.ones_like(v.u)), op)
    z = wt[:, :, None] * tool
    return z * (v.u / z.sum((0, 2)))[None, :, None]


def expand(v, z, S, keep):
    idx = v.labels[keep]
    out = np.zeros((len(idx), S.shape[-1]))
    for side in range(2):
        for j in range(5):
            out += z[side, keep, j, None] * S[side, idx[:, j]]
    out[np.arange(len(idx)), g.public(v)[keep]] += 1.0 - v.u[keep]
    return out


def conditional(v, z, S, lock):
    # Public-locked coordinates retain their original probability, including tie tests.
    pub = g.public(v)
    ans = pub.copy()
    free = ~lock
    same = np.repeat(lock[::2] & lock[1::2], 2)
    if same.all():
        return ans
    solo = lock & ~same
    live = np.flatnonzero(free)
    p = expand(v, z, S, free)
    peak = np.ones(len(pub))
    peak[free] = p.max(1)
    peak[solo] = 1.0 - v.u[solo]
    for side in range(2):
        col = S[side, v.labels[solo], pub[solo, None]]
        peak[solo] += (z[side, solo] * col).sum(1)
    cut = peak[::2] * peak[1::2] - 1.0e-12
    assert (cut > 0).all()
    for direction in (0, 1):
        take = live % 2 == direction
        idx = live[take]
        col = (p[take] * peak[idx ^ 1, None] >= cut[idx // 2, None]).argmax(1)
        ans[idx] = col
        peak[idx] = p[take, col]
    return ans


def prepare(seed, k, history, mode=None):
    R, F, law, port = b.w.world(seed, k, mode)
    choice, n = b.monitor(seed, R, port, True)
    S, other = b.w.tables(R, F, history, choice)
    return (S, law, other), {
        "probe": [0, n * 2, int(choice is None), int(choice is not None and choice[1])]
    }


def constrained(v, op, S, tables, wt, verify=True):
    pub = g.public(v)
    z = factors(v, op, wt)
    active = np.ones(len(pub), bool)
    pred = [g.vote(expand(v, z, R, active)) for R in tables]
    lock = np.any(np.stack(pred) == pub, axis=0)
    chosen = conditional(v, z, S, lock)
    if verify:

        def dense(R):
            return a.c.mix(h.project(v, op, R, True), wt)

        refs = [g.vote(dense(R)) for R in tables]
        np.testing.assert_array_equal(refs, pred)
        mass = dense(S)
        direct = legacy.guard(
            mass, np.where(np.any(np.stack(refs) == pub, axis=0), pub, -1), pub
        )[0]
        np.testing.assert_array_equal(chosen, direct)
        pooled = legacy.guard(mass, refs[0], pub)[0]
        return chosen, direct, lock, pooled, z
    return chosen, lock


def study_one(seed, k, trained, n, method=prepare, copy_rate=0.84):
    logger = {}
    tables = []

    def build(z, i):
        pack, data = method(z, i, b.w.experience(z, i, copy_rate))
        logger.update(data)
        tables.extend(pack[2][key] for key in ("pooled", "observed", "plain"))
        return pack

    def read(seed, k, trained, w, v, coef, act, y, S, pred, ctx, req):
        states = []
        for rec in (w, t.edit(w), w, t.edit(w)):
            wt = m.weights(rec, coef, act, y)
            states.append(constrained(v, trained[1][2], S, tables, wt))
        for idx in (0, 1):
            for x, y0 in zip(states[idx], states[idx + 2]):
                np.testing.assert_array_equal(x, y0)
        answer, ref, mask, pool, _ = states[0]
        pred.update(
            protected=answer, guarddirect=ref, guardedit=states[1][0], poolonly=pool
        )
        np.testing.assert_array_equal(
            mask,
            np.any(
                np.stack([pred[key] for key in ("pooled", "observed", "plain")])
                == g.public(v),
                axis=0,
            ),
        )
        logger["locks"] = [
            int((q & req).sum())
            for q in (
                mask,
                states[1][2],
                mask != states[1][2],
                answer != pred["memory"],
                answer != states[1][0],
                np.repeat(mask[::2] & mask[1::2], 2),
            )
        ]
        return logger

    report = a.c.b.a.report

    def scored(target, groups, pred, **kw):
        row = report(target, groups, pred, **kw)
        for key in ("memory", "plain", "observed", "pooled", "poolonly"):
            row["info"]["safe" + key] = calib.paired(
                target, groups, pred, "protected", key
            )
            if key in ("plain", "observed", "pooled"):
                assert row["info"]["safe" + key][3] == 0
        return row

    with (
        patch.object(m.initial_policy.base, "table", b.w.c.isolated.first),
        patch.object(a.c.b.a, "report", scored),
    ):
        return m.trial(seed, k, trained, n, builder=build, diagnostic=read)


def trial(seed, k, trained, n=256):
    return study_one(seed, k, trained, n)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
