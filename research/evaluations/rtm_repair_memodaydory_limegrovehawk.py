"""Can an omitted observation be recovered after editing the evidence?"""

import json

import numpy as np
import rtm_repair_memodaydory_eastwoldjay as i
import rtm_repair_memodaydory_meadowcreekwren as a
import rtm_repair_memodaydory_palecliffwren as h

SEEDS = range(180301001, 180301005)
SIZES = (12, 28, 56, 88)
full = h.dense("source")


def job(seed, k, n):
    return a.f.job(seed, k, n, SIZES)


def active(u, size):
    return 1 - 2 * u <= 2 * size * 1e-12


def event(seed, k, n, trained, rule):
    task = job(seed, k, n)
    coef, model = trained
    w = task.observe()
    s = task._episode
    u = a.e.types(s, model[0])
    j = (
        rule(w, u, (s.inv, s.log, task.size), model, coef)
        if rule is not None
        else a.e.h.choose(seed, task.n)
    )
    act = np.where(active(u, task.size), j, 3)
    y = task.ask(act)
    x = task.reveal()
    v = a.f.view(x, model, u)
    return (w, act, y, x, a.f.channels(v, model[2])), v


def state(ctx, trained, w=None):
    initial, act, y, _, _ = ctx
    return np.asarray(
        a.c.weights(
            a.h.channel(initial if w is None else w, trained[0], "memory"),
            np.minimum(act, 2),
            y,
        )
    )


def sample(seed, trained, rule, n):
    for k in range(8):
        ctx, v = event(seed + 3000 + 100 * k, k, n, trained, rule)
        yield v, a.c.mix(ctx[4], state(ctx, trained))


def fit(seed, trained, n=256):
    cap = 0.98 * a.risk(sample(seed, trained, None, n), 0)
    return [cap, *a.fit(list(sample(seed, trained, full, n)), cap)]


def edit(w, index=2):
    old = w.z.old.copy()
    old[index] *= -1
    return w._replace(z=w.z._replace(old=old))


def history(ctx, v, trained, z):
    w = ctx[0]
    rows = []
    for index in [None, 2, None, 2]:
        s = state(ctx, trained, w if index is None else edit(w, index))
        p = s[0] / s.sum(0)
        out = a.vote(v, a.c.mix(ctx[4], s), z)
        rows.append((out, p))
    for first, again in zip(rows[:2], rows[2:]):
        for x, y in zip(first, again):
            np.testing.assert_array_equal(x, y)
    return rows[:2]


def changes(rows, ref):
    return [int((x != y).sum()) for (x, _), (y, _) in zip(rows, ref)] + [
        int((np.abs(x - y) > 1e-12).sum()) for (_, x), (_, y) in zip(rows, ref)
    ]


def gate(z):
    def choose(w, u, log, model, coef):
        s, base = i.score(w, u / (1 + z * (1 - u)), log, model, coef)
        q = full(w, u, log, model, coef)
        gain = (s - base)[q, np.arange(len(u))]
        return np.where(gain <= 1e-12, 3, q)

    return choose


def trial(seed, k, trained, z, n=2048, policy=gate, extra=None):
    ctx, v = event(seed, k, n, trained, policy(z))
    base, vb = event(seed, k, n, trained, full)
    ref = history(base, vb, trained, z)
    rows = history(ctx, v, trained, z)
    pred, err = a.controls(ctx, trained, z, rows[0][0])
    assert (ctx[1][ctx[1] != 3] == base[1][ctx[1] != 3]).all()
    np.testing.assert_array_equal(ctx[3].x.left, base[3].x.left)
    pred.update(always=ref[0][0], after=rows[1][0], refedit=ref[1][0])
    info = {
        "route": a.a.counts(ctx[1]),
        "original": a.a.counts(base[1]),
        "drift": changes(rows, ref),
    }
    rules = {"plain": gate(0), "random": None} if extra is None else extra
    for key, rule in rules.items():
        other, vo = event(seed, k, n, trained, rule)
        obs = history(other, vo, trained, z)
        info[key] = a.a.counts(other[1]) + changes(obs, ref)
        pred[key] = obs[0][0]
    return a.c.report(ctx[3], pred, err, info)


def batch(seed):
    trained = a.c.fit(seed)
    params = fit(seed, trained)
    return [params, [trial(seed + 100 * k, k, trained, params[1]) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
