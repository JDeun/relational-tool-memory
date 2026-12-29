"""Stop local diagnostics when expected posterior variance reduction is small."""

import json
from copy import copy

import numpy as np
from rtm_repair_memodaydory_cloudhillauk import (
    a,
    ask,
    base,
    cal,
    chance,
    d,
    f,
    g,
    h,
    initial_policy,
    prices,
    probability,
    s,
    t,
    table,
    weights,
)

SEEDS = range(192101001, 192101005)


def kernel(hist, loc, models, proxy):
    w = np.array([1.0, 1.0, -1.0, -1.0])
    v = np.array([1.0, -1.0, 1.0, -1.0])
    u, b = proxy
    x, y = np.stack(models)[:, :, loc].transpose(1, 2, 0)[:, :, :, None]
    probs = (
        1
        + w * (x + hist[:, None, None] * y)
        + v * (u + hist[:, None, None] * b)
        + w * v * (x * u + y * b + hist[:, None, None] * (x * b + y * u))
    ) / 4
    assert probs.min() > 0 and abs(probs.sum(2) - 1).max() < 1e-12
    return probs


def value(p, l):
    q = p * l[0] + (1 - p) * l[1]
    post = p * l[0] / q
    assert abs(q @ post - p) < 1e-12
    return float(q @ ((post - p) ** 2)), post


def stop(panels, trained, fee=0.001):
    local = panels[-1]
    models = [cal.estimate(z, trained) for z in panels[:2]]
    hist, loc, w, v = local
    like = kernel(hist, loc, models, trained[0][:, 0])
    p = 0.5
    used = 0
    for j, l in enumerate(like):
        gain, post = value(p, l)
        if gain <= fee:
            break
        p = post[2 * int(w[j] < 0) + int(v[j] < 0)]
        used += 1
    return p * models[0] + (1 - p) * models[1], used, p


def trial(
    seed, k, trained, n=256, mode="pair", protect=None, initial=None, choose=stop
):
    panels = cal.portfolio(seed, k)
    est, used, pplus = choose(panels, trained)
    fee, fail = prices(seed, n)
    R, law = table(seed, k)
    task = d.job(seed, k, n)
    st = s.start(task, trained)
    w, u, _p, _rows, q = st
    safe = f.certificate(u, R)
    active = t.active(u, task.size)
    probe = copy(task)
    now = (
        initial_policy.decide(
            st, safe, fee, fail, initial_policy.train(seed, k, trained, est)
        )
        if initial is None
        else initial(st, safe, fee, fail, est)
    )
    ctx, v, r = s.finish(task, trained, st, np.where(now, q, 3))
    first, err = h.evaluate(ctx, v, r, trained, R)
    frozen = first["memory"].copy()
    req = chance(seed, n)
    S, law2 = d.graph(seed + 12000, k, 0.18)
    paths = h.project(v, trained[1][2], S)
    allowed = req & active & ~now & ~f.certificate(u, S)
    stats = probability(w, est, paths, fail)
    info = {}
    sign = cal.regime(seed)

    def run(rule):
        loc, z, second = ask(seed, probe, allowed, fee, fail, stats, rule, sign)
        take = loc < 3
        assert not (take & (ctx[1] < 3)).any()
        act = np.minimum(ctx[1], loc)
        cost = int(np.rint(fee[act < 3].sum() * 10000))
        info["calls_" + rule] = [
            int(take.sum()),
            second,
            int((take & (z == 0)).sum()),
            cost,
        ]
        return act, np.where(take, z, ctx[2]), base.merge(trained[0], est, take)

    act, y, coef = run(mode)
    pred, err2 = base.evaluate(w, act, y, v, trained, S, coef)
    for rule in ("single", "fixed", "pair"):
        if rule == mode:
            pred[rule] = pred["memory"]
            continue
        ip, z0, c0 = run(rule)
        post = a.c.weights(a.h.channel(w, c0, "memory"), np.minimum(ip, 2), z0)
        pred[rule] = g.vote(a.c.mix(paths, post))
    pred["unavailable"] = g.vote(a.c.mix(paths, r))
    np.testing.assert_array_equal(first["memory"], frozen)
    orig = d.job(seed, k, n)
    alt, v0, early = s.finish(orig, trained, s.start(orig, trained), q)
    x = h.project(v0, trained[1][2], R)
    pred["full"] = g.vote(a.c.mix(paths, early))
    for flip in (False, True):
        rec = t.edit(w) if flip else w
        key = "after" if flip else "memory"
        np.testing.assert_array_equal(
            g.vote(a.c.mix(x, t.state(alt, trained, rec))), first[key]
        )
    if protect is not None:
        protect(pred, v, w, coef, act, y, paths, trained)
    late = (ctx[1] == 3) & (act < 3)
    alts = cal.select(panels, trained)
    for key, model in (
        ("maxpanel", alts["memory"]),
        ("neutral", alts["average"]),
        ("hard", alts["hard"]),
        ("old", alts["old"]),
    ):
        post = weights(w, base.merge(trained[0], model, late), act, y)
        pred[key] = g.vote(a.c.mix(paths, post))
    info.update(
        panel=[used, int(used == 48), int(used == 0), int(abs(pplus - 0.5) > 0.45)]
    )
    out = {key: np.where(req, z, first.get(key, frozen)) for key, z in pred.items()}
    info.update(
        route=a.a.counts(act),
        timing=[
            int(active.sum()),
            int((ctx[1] < 3).sum()),
            int((act < 3).sum() - (ctx[1] < 3).sum()),
            int((act < 3).sum()),
        ],
        fees=[
            int(np.rint(fee[active].sum() * 10000)),
            int(np.rint(fee[ctx[1] < 3].sum() * 10000)),
            int(req.sum() // 2),
        ],
    )
    target = np.where(
        req, h.target(task, seed + 12000, law2), h.target(task, seed, law)
    )
    assert max(err, err2) < 2e-12
    return a.c.b.a.report(
        target,
        task._episode.task._type,
        out,
        error=max(err, err2),
        info=info,
        changed=int((out["memory"] != out["recent"]).sum()),
        conflict=int((out["memory"] != out["none"]).sum()),
    )


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
