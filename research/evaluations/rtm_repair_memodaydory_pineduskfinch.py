"""Fit a rank residual on independent transfer observations."""

import json
from copy import copy

import numpy as np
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
    t,
)
from rtm_repair_memodaydory_cloudhillauk import (
    initial_policy,
    weights,
)
from rtm_repair_memodaydory_cloudhillauk import (
    prices as oldprices,
)

SEEDS = range(193701001, 193701005)


def prices(seed, n):
    fee, fail = oldprices(seed, n)
    return np.where(fee > 0.003, 0.008, 0.001), fail


def table(seed, k):
    return d.graph(seed, k, (0.43, 0.69, 0.86, 0.96)[k // 2])


def observed(seed, k, counts=32, flat=0.22):
    return h.graph(seed, k, d.SIZES, d.WIDTH, counts=counts, flat=flat)


def features(R):
    width = R.shape[-1]
    ix = np.argsort(-R, axis=-1, kind="stable")[..., :2]
    cols = np.arange(width)
    return np.stack(
        [
            R,
            np.full_like(R, 1.0 / width),
            cols == ix[..., 0, None],
            cols == ix[..., 1, None],
        ],
        -1,
    )


def trainset(seed, k, counts=32, flat=0.22):
    R, law = observed(seed + 6000, k, counts, flat)
    rng = np.random.default_rng(seed + 24000)
    freq = (
        np.stack(
            [rng.multinomial(256, p) for p in law.reshape(-1, R.shape[-1])]
        ).reshape(R.shape)
        / 256.0
    )
    return R, freq


def fit(seed, k, counts=32, flat=0.22):
    R, Y = trainset(seed, k, counts, flat)
    x = features(R).reshape(-1, 4)
    return np.linalg.solve(x.T @ x + np.eye(4), x.T @ (Y - R).ravel())


def layer(R, beta, scale=1.0):
    raw = R + (features(R) @ beta) * scale
    if not np.any(beta) or not scale:
        return R.copy()
    pos = raw.clip(1.0e-10)
    return pos / pos.sum(2, keepdims=True)


def build(seed, k):
    beta = fit(seed, k)
    R, law = observed(seed + 12000, k)
    return layer(R, beta), law, {"plain": R, "inverted": layer(R, beta, -1.0)}


def inspect(seed, k, trained, w, v, coef, act, y, S, pred, ctx, req):
    return {"weight": fit(seed, k).tolist()}


def trial(
    seed,
    k,
    trained,
    n=256,
    mode="pair",
    protect=None,
    initial=None,
    diagnostic=inspect,
    builder=build,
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
    S, law2, other = builder(seed, k)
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
    here = weights(w, coef, act, y)
    for key, alt_table in other.items():
        pred[key] = g.vote(a.c.mix(h.project(v, trained[1][2], alt_table), here))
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
