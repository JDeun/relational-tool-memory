"""Cache the two learned projections before updating evidence."""

import json
from copy import copy

import numpy as np
import rtm_repair_memodaydory_cedarfieldchat as initial_policy
import rtm_repair_memodaydory_frostedelmgull as net
from rtm_repair_memodaydory_ashenridgerail import (
    a,
    ask,
    base,
    cal,
    chance,
    d,
    f,
    g,
    h,
    probability,
    s,
    setup,
    t,
)

SEEDS = range(191501001, 191501005)


def table(seed, k):
    return d.graph(seed, k, (0.48, 0.77, 0.91, 0.975)[k // 2])


def prices(seed, n):
    fee, fail = setup(seed, n)
    return np.where(fee > 0.003, 0.006, 0.002), fail


def tools(state):
    x, nets, den = state
    out = []
    for j, (gate, up, down) in enumerate(nets):
        z = np.maximum(net.activate(x, gate, up) @ down, 0.0)
        z[z.sum(1) == 0] = 1.0
        out.append(z * (den[j] / z.sum(1))[:, None])
    return np.stack(out)


def cache(v, tool, R, individual=False):
    top, tail, cert = d.shortlist(R)
    pub = g.public(v)
    ids = np.column_stack(
        [
            pub,
            top[0, v.labels].reshape(len(pub), -1),
            top[1, v.labels].reshape(len(pub), -1),
        ]
    )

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


def weights(w, coef, act, y):
    return np.asarray(
        a.c.weights(a.h.channel(w, coef, "memory"), np.minimum(act, 2), y)
    )


def inspect(seed, k, trained, w, v, coef, act, y, S, pred, ctx, req):
    op = trained[1][2]
    tool = tools(net.setup(v, net.fit(seed, op, factor=True)))
    np.testing.assert_allclose(tool, d.e.inputs(v, op), atol=1e-12, rtol=0.0)
    bank = cache(v, tool, S)
    fallback = 0
    for flip in (False, True, False, True):
        wt = weights(t.edit(w) if flip else w, coef, act, y)
        z, mask = d.read(bank, wt, v, S)
        fallback += int(mask.sum())
        np.testing.assert_array_equal(z, pred["after" if flip else "memory"])
        if not flip:
            pred["cached"] = z
    return {"bank": [len(v.u), fallback, int((pred["after"] != pred["memory"]).sum())]}


def trial(
    seed, k, trained, n=256, mode="pair", protect=None, initial=None, diagnostic=inspect
):
    est = cal.select(cal.portfolio(seed, k), trained)["memory"]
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
    info.update(diagnostic(seed, k, trained, w, v, coef, act, y, S, pred, ctx, req))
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
