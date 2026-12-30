"""Use conditional pair evidence to dispatch a single posterior computation."""

import json
from copy import copy
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_alderbrooksnipe as prev
import rtm_repair_memodaydory_ivorycliffwren as a
from rtm_repair_memodaydory_ivorycliffwren import (
    allocation,
    c,
    cal,
    contrast,
    d,
    dp,
    env,
    execute,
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
    patch,
    peak,
    probes,
    q,
    recent,
    s,
    screened,
    shared,
    snapshot,
    t,
    tables,
    u,
    unpack,
)

SEEDS = range(232901001, 232901005)

ARMS = ("memory", "direct", "expanded", "external", "fixed", "four", "learned")
CONTROLS = ARMS + ("balanced", "inverse", "uniform", "negative", "output")
SIZES = (256, 1024)


def pairs(feat, pool, expanded):
    ids = pool[np.lexsort((pool, -np.round(feat.rhs[pool] ** 2, 9)))[:8]]
    i, j = np.triu_indices(8, 1)
    X = np.stack([feat.col(v) for v in ids], axis=1)
    r = feat.rhs[ids]
    k = (X.T @ X)[i, j]
    D = feat.diag
    V = D - k * k / D
    assert V.min() > 2.99999999
    ll = (r[i] ** 2 / D + (r[j] - k * r[i] / D) ** 2 / V) / 1.68 - 0.5 * np.log(
        D * V / 9.0
    )
    if expanded:
        idx = np.stack((i, j), 1)
        U = X[:, idx].transpose(1, 0, 2)
        G = U.transpose(0, 2, 1) @ U + 3.0 * np.eye(2)
        b = r[idx]
        beta = np.linalg.solve(G, b[..., None])[..., 0]
        dense = (beta * b).sum(1) / 1.68 - 0.5 * np.log(np.linalg.det(G) / 9.0)
        np.testing.assert_allclose(ll, dense, rtol=0, atol=2.0e-10)
        ll = dense
    return np.logaddexp.reduce(ll)


def evidence(feat, first, arm, seed):
    ids, _ = inferred.hypotheses(first)
    support = np.zeros(len(feat.rhs), bool)
    support[ids] = True
    inside = np.flatnonzero(support)
    outside = np.flatnonzero(~support)
    if arm == "balanced":
        outside = shared.fresh(seed, 52).choice(
            outside, size=len(inside), replace=False
        )
    expanded = arm == "expanded"
    return round(
        float(pairs(feat, outside, expanded) - pairs(feat, inside, expanded)), 9
    )


def rescore(v, z, S, lock, L, H, signal, base):
    p = layer.expand(v, z, S, np.ones(len(lock), bool))
    correction = (L - H) * (0.5 * (signal - base).reshape(L.shape[:2]))[..., None]
    for side in range(2):
        for j in range(5):
            p += z[side, :, j, None] * correction[side, v.labels[:, j]]
    pub = g.public(v)
    saved = p[lock, pub[lock]]
    p[lock] = 0.0
    p[lock, pub[lock]] = saved
    best = p.max(1)
    cut = best[::2] * best[1::2] - 1.0e-12
    assert (cut > 0).all()
    ans = pub.copy()
    ans[::2] = (p[::2] * best[1::2, None] >= cut[:, None]).argmax(1)
    left = p[np.arange(0, len(p), 2), ans[::2]]
    ans[1::2] = (p[1::2] * left[:, None] >= cut[:, None]).argmax(1)
    return ans


def threshold(x, quality):
    x = np.asarray(x)
    w = np.asarray(quality) @ [1, 1, 2]
    return float(
        max(np.r_[x.min() - 1.0, np.unique(x)], key=lambda v: (w[x > v].sum(), v))
    )


def train(seed):
    start = now()
    base = a.train(seed, True)
    model = unpack(base["params"])
    scores = []
    quality = []
    for offset in (40, 45):
        for k in range(8):
            z = seed + offset + 100 * k
            link = []
            fixed = episode(z, k, 256, *model, "fixed", link=link)[0]
            four = episode(z, k, 256, *model, "four")[0]
            scores.append(link[0])
            quality.append(np.subtract(four[3], fixed[3]).tolist())
    base["params"][-1] = [[threshold(scores, quality)]]
    base.update(quality=quality, fit=now() - start, peak=peak())
    return base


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
    x = None
    if arm in ("four", "fixed", "uniform"):
        take, value = a.choose(policy, x, arm)
        if trace is not None and arm == "fixed":
            x = evidence(feat, first, arm, seed)
    elif arm == "learned":
        value = prev.evidence(feat, first, "memory")
        take = value > 0.0
    else:
        value = evidence(feat, first, arm, seed)
        take = value > float(policy[0][0])
        if arm == "inverse":
            take = not take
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
    pick = np.full(len(req), not take or arm == "output", bool)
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
    evaluated = 0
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
        S = u.p.route(L, H, signals[1] if arm == "output" else signals[0])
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
                evaluated += len(ix) * 3
                base, lock = refout, reflock
            else:
                z = layer.factors(vs, op, wt[:, ix])
                lock = carry[ix].copy() if j % 2 else np.zeros(len(ix), bool)
                lock |= vs.u < 0.5 - 1.0e-8
                for tab in refs:
                    # Joint tie-breaking still needs the protected partner when either side is live.
                    free = np.repeat(~(lock[::2] & lock[1::2]), 2)
                    evaluated += int(free.sum())
                    if not free.any():
                        break
                    lock[free] |= (
                        g.vote(layer.expand(vs, z, tab, free)) == pub[ix[free]]
                    )
                base = layer.conditional(vs, z, S, lock)
                if check:
                    np.testing.assert_array_equal(base, refout)
                    np.testing.assert_array_equal(lock, reflock)
            if arm == "output" and j % 2 and take:
                base = rescore(vs, z, S, lock, L, H, signals[0], signals[1])
                if check:
                    np.testing.assert_array_equal(
                        base,
                        layer.conditional(vs, z, u.p.route(L, H, signals[0]), lock),
                    )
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
        link.extend(
            [
                actions,
                late,
                reply,
                req,
                snapshot([carry, history[0][0], history[0][1], history[1][1]]),
            ]
        )
    if trace is not None:
        trace.extend([evaluated, 12 * int(req.sum())])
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


def audit(rows):
    baseline = rows["memory"]
    for arm in ("direct", "expanded", "external"):
        assert baseline == rows[arm], arm
    assert baseline == rows["four" if baseline[-1] else "fixed"]
    if not baseline[-1]:
        assert baseline == rows["output"]
    assert rows["output"][1][:8] == rows["fixed"][1][:8]
    assert rows["output"][-1] == baseline[-1]
    for arm in ("balanced", "inverse", "learned"):
        assert rows[arm] == rows["four" if rows[arm][-1] else "fixed"]
    for it in rows.values():
        assert it[1][-1] == 384 and it[1][5] <= it[1][4] and it[7][0] >= it[7][1]
        assert it[7][0] == baseline[7][0]
        np.testing.assert_array_equal(
            np.subtract(it[3], it[2]), np.subtract(it[4], it[5])
        )


def trial(seed, k, n, model):
    rows = {}
    observed = {}
    trace = {}
    for arm in CONTROLS:
        facts = []
        detail = []
        out = episode(seed, k, n, *model, arm, True, link=facts, details=detail)[0]
        rows[arm] = out
        observed[arm] = detail
        trace[arm] = facts
    audit(rows)
    assert trace["fixed"][7] == trace["output"][7]
    for j in (3, 4, 5, 6):
        np.testing.assert_array_equal(trace["fixed"][j], trace["output"][j])
    for j in (3, 4, 5, 6):
        np.testing.assert_array_equal(trace["memory"][j], trace["expanded"][j])
    return {
        "paths": rows,
        "changes": {
            key: contrast(observed["memory"], v) for key, v in observed.items()
        },
        "threshold": float(model[-1][0][0]),
        "margin": [trace[k][2] for k in ("memory", "balanced", "learned")],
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
