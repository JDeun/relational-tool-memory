"""Use a fresh intervention reference, then recompute public masks after edits."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_junehillchat as e
import rtm_repair_memodaydory_maplefordjay as c
import rtm_repair_memodaydory_pineduskfinch as m
from rtm_repair_memodaydory_pineduskfinch import a, d, g, h, t

SEEDS = range(197701001, 197701005)


def sentinel(seed, env, n=128):
    # Isolated reference device, with the same hidden wiring but independent draws.
    key = c.stream(seed, 1).choice(6, 2, replace=False)[0]
    error, draw = (c.stream(seed, j) for j in (4, 5))

    def ask(flags):
        move = flags[:, key] ^ (error.random(n) < 0.08)
        if env == "reversed":
            move = ~move
        if env == "constant":
            move = np.zeros_like(move)
        u = draw.random(n)
        return np.where(u < np.where(move, 0.18, 0.65), 1, np.where(u < 0.83, -1, 0))

    return ask


def identify(seed, ask, n=128):
    gen = c.stream(seed, 6)
    scores = []
    for j in range(6):
        off = gen.choice([False, True], size=(n, 6))
        on = off.copy()
        off[:, j], on[:, j] = False, True
        scores.append(float(np.mean((ask(off) - ask(on)) * 0.5)))
    valid = np.flatnonzero(np.abs(scores) > np.sqrt(2.0 * np.log(12 / 0.05) / n))
    return None if len(valid) != 1 else (valid[0], scores[valid[0]] < 0)


def prepare(seed, k, env):
    R0, F0, Y, _ = c.simulator(seed, k, True)
    fits, ids = c.candidates(R0, F0, Y)
    ob = ids[0]
    result = identify(seed, sentinel(seed, env))
    R, F, law = c.simulator(seed, k, False, env)
    pooled = m.layer(R, fits[0][2])
    historical = c.shift.predict(R, F[..., ob], fits[ob])
    if result is None:
        table = R
        opposite = pooled
    else:
        key, reverse = result
        table = c.shift.predict(R, F[..., key] ^ reverse, fits[key])
        opposite = c.shift.predict(R, ~F[..., key] ^ reverse, fits[key])
    data = [
        int(result is None),
        int(result is not None and result[1]),
        int(result is not None and result[0] in ids),
        1536,
    ]
    return (
        table,
        law,
        {"plain": R, "observed": historical, "pooled": pooled, "swapped": opposite},
    ), data


def guard(score, pool, public):
    prob = score / score.sum(1, keepdims=True)
    locked = pool == public
    permitted = (np.arange(prob.shape[1]) == public[:, None]) | (~locked[:, None])
    p = np.where(permitted, prob, 0.0)
    x, y = p[::2], p[1::2]
    col = y.max(1)
    cut = x.max(1) * col - 1.0e-12
    assert np.all(cut > 0)
    first = (x * col[:, None] >= cut[:, None]).argmax(1)
    second = (x[np.arange(len(first)), first, None] * y >= cut[:, None]).argmax(1)
    chosen = np.column_stack((first, second)).ravel()
    np.testing.assert_array_equal(chosen[locked], public[locked])
    return chosen, locked


def evaluate(seed, k, trained, n, env):
    info = {}
    pooled = []

    def build(z, i):
        bundle, data = prepare(z, i, env)
        pooled.append(bundle[-1]["pooled"])
        info["discovery"] = data
        return bundle

    def read(seed, k, trained, w, v, coef, act, y, S, pred, ctx, req):
        public = g.public(v)
        states = []
        for rec in (w, t.edit(w), w, t.edit(w)):
            wt = m.weights(rec, coef, act, y)

            def path(table, explicit=False, wt=wt):
                return a.c.mix(h.project(v, trained[1][2], table, explicit), wt)

            pool = g.vote(path(pooled[0]))
            scores = path(S)
            answer, locked = guard(scores, pool, public)
            direct, _ = guard(path(S, True), g.vote(path(pooled[0], True)), public)
            np.testing.assert_array_equal(answer, direct)
            states.append((wt, pool, answer, locked))
        for x, y0 in zip(states[:2], states[2:]):
            for z, z0 in zip(x, y0):
                np.testing.assert_array_equal(z, z0)
        _, pool, chosen, mask = states[0]
        np.testing.assert_array_equal(pool, pred["pooled"])
        pred.update(
            protected=chosen,
            guardedit=states[1][2],
            guarddirect=guard_direct(v, S, pooled[0], states[0][0], public, trained),
        )
        np.testing.assert_array_equal(pred["guarddirect"], chosen)
        info["locks"] = [
            int((x & req).sum())
            for x in (
                mask,
                states[1][3],
                mask != states[1][3],
                chosen != pred["memory"],
                chosen != states[1][2],
            )
        ]
        return info

    report = a.c.b.a.report

    def scored(target, groups, pred, **kw):
        row = report(target, groups, pred, **kw)
        for key in ("memory", "plain", "pooled", "observed"):
            row["info"]["safe" + key] = e.paired(target, groups, pred, "protected", key)
        assert row["info"]["safepooled"][3] == 0
        return row

    with (
        patch.object(m.initial_policy.base, "table", c.isolated.first),
        patch.object(a.c.b.a, "report", scored),
    ):
        return m.trial(seed, k, trained, n, builder=build, diagnostic=read)


def guard_direct(v, table, pool, wt, public, trained):
    def explicit(R):
        return a.c.mix(h.project(v, trained[1][2], R, True), wt)

    return guard(explicit(table), g.vote(explicit(pool)), public)[0]


def trial(seed, k, trained, n=256):
    return evaluate(seed, k, trained, n, "stable")


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
