"""Learn a device-level choice from sufficient statistics before fitting either expert."""

import json
from copy import copy
from time import perf_counter_ns as now
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_willowlakewren as d
import rtm_repair_memodaydory_winterheathswift as c
from rtm_repair_memodaydory_greenvalleydove import screened, snapshot, tables
from rtm_repair_memodaydory_willowlakewren import (
    cal,
    dp,
    env,
    fast,
    fusion,
    g,
    gate,
    gates,
    group,
    h,
    inferred,
    layer,
    m,
    peak,
    probes,
    q,
    recent,
    s,
    shared,
    t,
    u,
)

SEEDS = range(231901001, 231901005)
ARMS = (
    "memory",
    "direct",
    "expanded",
    "external",
    "fixed",
    "four",
    "mean",
    "opposite",
    "uniform",
    "negative",
    "output",
)
OFFSETS = (40, 45)


def statistics(h, first, y, u0):
    ids, _ = inferred.hypotheses(first)
    power = h.rhs**2 / h.diag
    old = power[ids]
    aligned = old.sum(axis=1)
    top = np.partition(power, len(power) - 4)[-4:]
    return np.array(
        [
            aligned[0],
            aligned.max(),
            aligned.mean(),
            aligned[0] - aligned.max(),
            power.reshape(-1, 42)[first[0]].max(),
            top.sum(),
            top.max(),
            np.mean(y != 0),
            u0[:2].mean(),
            abs(u0[0] - u0[1]),
        ]
    )


def learn(x, y, penalty=16.0):
    center = x.mean(0)
    scale = np.maximum(x.std(0), 1.0e-8)
    z = (x - center) / scale
    avg = y.mean()
    slope = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (y - avg))
    return center, scale, np.r_[avg, slope]


def score(policy, x, arm):
    center, scale, param = policy
    z = (x - center) / scale
    if arm == "mean":
        z[:5] = 0
    if arm == "opposite":
        z[:5] *= -1
    return round(float(param[0] + z @ param[1:]), 9)


def choose(policy, x, arm):
    if arm in ("fixed", "four", "uniform"):
        return arm != "fixed", 0.0
    value = score(policy, x, arm)
    return value > 0.0, value


def execute(h, first, F, M, mode):
    if mode == "four":
        return gates.apply(F, M, gates.fit(h, first, "four"))
    if mode == "uniform":
        with patch.object(
            gates, "prior_mass", lambda *_: np.full(len(h.rhs), 1.0 / len(h.rhs))
        ):
            return gates.apply(F, M, gates.fit(h, first, "four"))
    assert mode == "fixed"
    coeff = inferred.posterior(h, first, h.mat is not None)[0]
    return inferred.select(F, M, coeff)[0]


def collect(seed, k, arm, policy, u0, trace=None):
    R0, F0, bad, clean, ids = recent.incident(seed, k)
    log = group.Compact(R0, F0, bad)
    old = {}

    def historical(s, t, old_device=False, regime=None):
        assert old_device
        obj = inferred.device(s, t, True, regime)
        old["R"], old["M"] = obj[0], obj[2]
        return obj

    with patch.object(u, "circuit", historical):
        prior, past = u.past(seed, k)
    R, F, M, law, ask, _ = inferred.device(seed, k)
    obs, held, _ = shared.observations(seed, R, ask)

    assert len(past[-1]) == 768 and len(obs[-1]) == 384 and not held[obs[1]].any()
    first = gates.history(old["R"], old["M"], past, prior)
    feat = gates.Features(R, M, obs, arm == "expanded")
    start = now()
    x = (
        statistics(feat, first, obs[-1], u0)
        if trace is not None or arm not in ("fixed", "four", "uniform")
        else None
    )
    take, value = choose(policy, x, arm)
    gate_cost = now() - start
    key = "uniform" if arm == "uniform" else ("four" if take else "fixed")
    vals = execute(feat, first, F, M, key)
    if arm == "negative":
        vals = -vals
    early = execute(feat, first, F, M, "fixed") if arm == "output" and take else vals
    if trace is not None:
        trace.extend([x, take, value])
    return (
        log,
        (ids, bad.ravel()[ids], clean.ravel()[ids]),
        R,
        F,
        (vals, early),
        gate_cost,
        law,
        held,
        len(obs[-1]),
        take,
    )


def episode(
    seed,
    k,
    n,
    trained,
    settings,
    policy,
    arm,
    check=False,
    trace=None,
    link=None,
    details=None,
):
    start = now()
    job = d.new_job(seed, k, n)
    coef, model = trained
    op = model[2]
    est, theta, choose = settings[k]
    fee, fail = m.prices(seed, n)
    R, law = m.table(seed, k)
    st = s.start(job, trained)
    w, prob, _, _, loc = st
    safe = fast.certificate(prob, R)
    act = gate.decide(st, safe, fee, fail, theta)
    probe = copy(job)
    ctx, v, wt = s.finish(job, trained, st, np.where(act, loc, 3), False)
    first = fast.read(fast.prepare(v, op, R, safe), wt, v, R)[0]
    req = dp.chance(seed, n)
    stamp = [start, now()]
    log, change, P, F, signals, X, law2, held, observed_count, take = collect(
        seed, k, arm, policy, v.u, link
    )
    read = log.refit if arm == "external" else log.fit
    prior = read()
    L, H, refs = tables(P, F, prior)
    initial = np.full(2 * n, not take or arm == "output", bool)
    stamp.append(now())
    expanded = arm == "expanded"
    paths, open0 = c.dispatch(
        v, op, L, H, (signals[1], signals[1]), initial, prob, expanded
    )
    allowed = req & t.active(prob, job.size) & ~act & open0
    stats = dp.probability(w, est, paths, fail)
    late, obs, second = dp.ask(
        seed, probe, allowed, fee, fail, stats, "pair", cal.regime(seed)
    )
    need = late < 3
    assert not (need & (ctx[1] < 3)).any()
    y = np.where(need, obs, ctx[2])
    combined = np.minimum(late, ctx[1])
    wt = m.weights(w, env.merge(coef, est, need), combined, y)
    del paths, stats
    stamp.append(now())
    choices = choose(ctx[3], model[0], v.u)
    pub = g.public(v)
    t0 = now()
    S = u.p.route(L, H, signals[1])
    diagnostic = []
    if arm == "short" or expanded:
        allow = req if expanded else c.eligible(v, req)
        before, ids, aa, _ = (fusion.reference if expanded else fusion.fused)(
            v, op, wt, S, refs, allow, choices
        )
        actions = np.full(len(req), -1)
        actions[ids] = aa
        diagnostic = [0, int((req & ~allow).sum() // 2), 0]
    else:
        before, actions = screened(v, op, wt, S, refs, req, choices, diagnostic)
    before = np.where(req, before, pub)
    ids = np.flatnonzero(actions >= 0)
    kind = actions[ids]
    if trace is not None:
        trace.extend([now() - t0, diagnostic[0], X, *diagnostic[1:]])
    if check:
        expected = fusion.reference(v, op, wt, S, refs, req, choices)
        for v1, v2 in zip(
            (before[req], ids, kind), (expected[0][req], *expected[1:3]), strict=True
        ):
            np.testing.assert_array_equal(v1, v2)
    assert len(ids) == len(np.unique(ids // 2)) and np.all(before[ids] != pub[ids])
    pick = np.full(len(req), not take, bool)
    ix = np.flatnonzero(req)
    cap = max(1, len(ix)) if expanded else 256
    blocks = [ix[pos : pos + cap] for pos in range(0, len(ix), cap)]
    reply = probes.audit(ctx[3], ids, kind)
    no, yes = [np.stack([p[j] for p in choices])[kind, ids] for j in (1, 2)]
    change_u = v.u.copy()
    change_u[ids] = np.where(reply, yes, no)
    viewed = v._replace(u=change_u)
    stamp.append(now())
    history = []
    carry = np.zeros(len(req), bool)
    for j in range(4):
        if j:
            for step in (3, 2, 1) if j == 2 else (1, 2, 3):
                d.edit(log, change, step, j == 2, j - 1)
            fit = read()
            L, H, refs = tables(P, F, fit)
        else:
            fit = prior
        if check:
            exact = log.refit()
            assert exact[0] == fit[0]
            np.testing.assert_allclose(fit[1], exact[1], rtol=0, atol=2e-12)
        out = first.copy()
        locked = np.zeros(len(req), bool)
        S = u.p.route(L, H, signals[0])
        for ix in blocks:
            vs = fusion.subset(viewed, ix)
            if expanded or check:
                refout, reflock = layer.constrained(vs, op, S, refs, wt[:, ix], False)
                if j % 2:
                    reflock |= carry[ix]
                    refout = layer.conditional(
                        vs, layer.factors(vs, op, wt[:, ix]), S, reflock
                    )
            if expanded:
                base, lock = refout, reflock
            else:
                z = layer.factors(vs, op, wt[:, ix])
                active = np.ones(len(ix), bool)
                lock = carry[ix].copy() if j % 2 else np.zeros(len(ix), bool)
                for tab in refs:
                    lock |= g.vote(layer.expand(vs, z, tab, active)) == pub[ix]
                base = layer.conditional(vs, z, S, lock)
                if check:
                    np.testing.assert_array_equal(base, refout)
                    np.testing.assert_array_equal(lock, reflock)
            out[ix] = base
            locked[ix] = lock
        if j == 0:
            carry = req & ((out == pub) | (before == pub))
        current = (
            out,
            locked,
            fit[0],
            np.array(fit[1]),
            snapshot([log.events, log.count]),
        )
        if j < 2:
            history.append(current)
        else:
            assert all(
                np.array_equal(a, b0)
                for a, b0 in zip(history[j - 2], current, strict=True)
            )
        stamp.append(now())
    if link is not None:
        link.extend([actions, late, reply, req])
    digest = snapshot(
        [
            initial,
            late,
            obs,
            pick,
            before,
            actions,
            reply,
            change_u,
            carry,
            *[item[i] for item in history for i in (0, 1, 2, 4)],
        ]
    )
    target = np.where(req, h.target(job, seed + 12000, law2), h.target(job, seed, law))
    right = history[0][0] == target
    final = history[1][0] == target
    types = []
    for label in (0, 1):
        mask = job._episode.task._type == label
        types.append(
            [
                int(np.sum(mask & c0))
                for c0 in (mask, right, ~right & final, right & ~final)
            ]
        )
    calls = [
        int(z)
        for z in (
            (ctx[1] < 3).sum(),
            need.sum(),
            (need & (obs == 0)).sum(),
            second,
            req.sum() // 2,
            len(ids),
            (kind == 0).sum(),
            reply.sum(),
            (initial & req).sum() // 2,
            (pick & req).sum() // 2,
            ((initial != pick) & req).sum() // 2,
            round(fee[combined < 3].sum() * 10000),
            observed_count,
        )
    ]

    def gains(a, b0):
        return [int((a[j::2] & ~b0[j::2]).sum()) for j in (0, 1)] + [
            int((a.reshape(-1, 2).all(1) & ~b0.reshape(-1, 2).all(1)).sum())
        ]

    uid = (~job._stay).astype(int) * law2.shape[1] + job._episode.task.target(
        job._episode.w
    )
    group = job._episode.task._type.astype(bool)
    reserved = req & group & held[uid]
    if details is not None:
        details.extend([final, group, reserved])
    item = [
        digest,
        calls,
        q.hits(right),
        q.hits(final),
        gains(final, right),
        gains(right, final),
        types,
        [int(reserved.sum()), int((reserved & final).sum())],
        int(take),
    ]
    return item, np.diff(stamp + [now()]).tolist()


def train(seed, base_only=False):
    before = peak()
    start = now()
    fitted = d.fit_shared(seed)
    coef, (typ, base, op) = fitted
    params = d.tune(seed, fitted, "four")
    base_time = now() - start
    X = []
    values = []
    quality = []
    policy = []
    if not base_only:
        net = d.compiled("memory", fitted, params)
        for offset in OFFSETS:
            for k in range(8):
                z = seed + offset + 100 * k
                one = []
                a = episode(z, k, 256, *net, [], "fixed", link=one)[0]
                b = episode(z, k, 256, *net, [], "four")[0]
                diff = np.subtract(b[3], a[3])
                X.append(one[0])
                values.append(float(diff @ [0.25, 0.25, 0.5]))
                quality.append(diff.tolist())
        policy = [q.tolist() for q in learn(np.stack(X), np.asarray(values))]
    data = [
        coef.tolist(),
        typ.rate,
        typ.table.tolist(),
        d.pack(base),
        d.pack(op),
        params,
        policy,
    ]
    return {
        "before": before,
        "peak": peak(),
        "fit": now() - start,
        "setup": base_time,
        "quality": quality,
        "params": data,
    }


def unpack(data):
    coef, rate, table, base, op, params, par = data
    trained = (
        np.asarray(coef),
        (d.b.c.Model(rate, np.asarray(table)), d.unpack(base), d.unpack(op)),
    )
    return (*d.compiled("memory", trained, params), [np.asarray(j) for j in par])


def audit(rows):
    baseline = rows["memory"]
    for arm in ("direct", "expanded", "external"):
        assert baseline == rows[arm], arm
    assert baseline == rows["four" if baseline[-1] else "fixed"]
    if not baseline[-1]:
        assert baseline == rows["output"]
    assert rows["output"][1][:8] == rows["fixed"][1][:8]
    assert rows["output"][-1] == baseline[-1]
    for arm in ("mean", "opposite"):
        assert rows[arm] == rows["four" if rows[arm][-1] else "fixed"]
    for it in rows.values():
        assert it[1][-1] == 384 and it[1][5] <= it[1][4] and it[7][0] >= it[7][1]
        assert it[7][0] == baseline[7][0]
        np.testing.assert_array_equal(
            np.subtract(it[3], it[2]), np.subtract(it[4], it[5])
        )


def contrast(x, y):
    a, g0, held = x
    b, h0, other = y
    assert np.array_equal(g0, h0) and np.array_equal(held, other)
    i, j = (a.reshape(-1, 2).all(1), b.reshape(-1, 2).all(1))
    result = [int((i & ~j).sum()), int((j & ~i).sum())]
    for part in (~g0, g0, held):
        result.extend([int((a & ~b & part).sum()), int((~a & b & part).sum())])
    return result


def allocation(data):
    # Scoring only. No access to these differences during training or prediction.
    from itertools import product

    fixed, four = [
        np.array([row["paths"][arm][3] for row in data]) for arm in ("fixed", "four")
    ]
    mask = np.array(list(product((0, 1), repeat=8)))
    take = np.array([row["paths"]["memory"][-1] for row in data])
    delta = four - fixed
    m = int(take.sum())
    allg = mask @ delta
    pool = allg[mask.sum(1) == m]
    mean = m * delta.mean(0)
    var = m * (8 - m) / (8 * 7) * np.sum((delta - delta.mean(0)) ** 2, axis=0)
    np.testing.assert_allclose(pool.mean(0), mean, atol=1e-12)
    np.testing.assert_allclose(pool.var(0), var, atol=1e-12)
    best = np.maximum(delta.sum(0), 0)

    def wins(mat):
        return int(np.all(mat > best, axis=1).sum())

    np.testing.assert_array_equal(pool.max(0), np.sort(delta, axis=0)[8 - m :].sum(0))
    return [
        m,
        len(pool),
        wins(pool),
        wins(allg),
        *(v.tolist() for v in (take @ delta, mean, var, pool.max(0), best)),
    ]


def trial(seed, k, n, model):
    rows = {}
    observed = {}
    trace = {}
    for arm in ARMS:
        facts = []
        detail = []
        out = episode(seed, k, n, *model, arm, True, link=facts, details=detail)[0]
        rows[arm] = out
        observed[arm] = detail
        trace[arm] = facts
    audit(rows)
    for j in (3, 4, 5, 6):
        np.testing.assert_array_equal(trace["fixed"][j], trace["output"][j])
    for j in (3, 4, 5, 6):
        np.testing.assert_array_equal(trace["memory"][j], trace["expanded"][j])
    return {
        "paths": rows,
        "changes": {
            key: contrast(observed["memory"], v) for key, v in observed.items()
        },
        "margin": [trace[k][2] for k in ("memory", "mean", "opposite")],
    }


def batch(seed):
    fit = train(seed)
    model = unpack(fit["params"])
    data = [trial(seed + 100 * k, k, 256, model) for k in range(8)]
    return [data, allocation(data), fit["quality"]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
