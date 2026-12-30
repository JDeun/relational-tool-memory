"""Rank the value of information before making the first call."""

import json
from copy import copy
from time import perf_counter_ns as now

import numpy as np
from rtm_repair_memodaydory_fieldashswift import (
    c,
    cal,
    collect,
    contrast,
    d,
    dp,
    env,
    fast,
    fusion,
    g,
    gate,
    h,
    layer,
    m,
    probes,
    proposal,
    q,
    revise,
    s,
    screened,
    snapshot,
    t,
    tables,
    train,
    u,
    unpack,
)
from rtm_repair_memodaydory_goldenbaytern import rank_values

SEEDS = range(237901001, 237901005)

ARMS = ("memory", "direct", "expanded", "external", "mask", "output", "reverse")
CONTROLS = ARMS + ("uniform", "negative")


def value(rows, prob, loc, check=False):
    m0, P, Q = rows
    ix = loc, np.arange(len(loc))
    p, q = P[ix], Q[ix]
    motion = 0.45 * prob * abs(q - m0 * p)
    gain = prob * np.maximum(0.0, abs(0.05 * p + 0.45 * q) - abs(0.05 + 0.45 * m0))
    if check:
        base = 0.55 + 0.45 * m0
        expect = np.zeros(len(prob))
        flip = np.zeros(len(prob))
        prior = np.zeros(len(prob))
        for sign in (-1.0, 1.0):
            w0, w1 = dp.a.c.weights(rows, loc, np.full(len(prob), sign))
            mass = 0.5 * (w0 + w1)
            assert np.all(mass > 0.0)
            post = w0 / (w0 + w1)
            prior += mass * post
            expect += mass * abs(post - base)
            flip += mass * np.maximum(post, 1.0 - post)
        np.testing.assert_allclose(prior, base, atol=2.0e-12, rtol=0)
        np.testing.assert_allclose(motion, prob * expect, atol=2.0e-12, rtol=0)
        np.testing.assert_allclose(
            gain, prob * (flip - np.maximum(base, 1.0 - base)), atol=2.0e-12, rtol=0
        )
    return np.array([motion, gain, prob])


def match(score, eligible, stratum):
    labels = np.zeros(score.shape, int)
    for code in np.unique(stratum[eligible]):
        ids = np.flatnonzero(eligible & (stratum == code))
        order = ids[np.argsort(score[ids], kind="stable")]
        k = len(order) // 2
        high, low = order[::-1][:k], order[:k]
        unequal = score[high] - score[low] > 1.0e-12
        labels[high[unequal]] = 1
        labels[low[unequal]] = -1
    assert labels.sum() == 0 and not labels[~eligible].any()
    return labels


def strata(fee, fail, prob):
    return (
        np.searchsorted([0.5, 0.78, 0.9, 0.98], prob, side="right")
        + 5 * (fee > 0.003)
        + 10 * (fail > 0)
    )


def select(arm, y, need):
    if arm in ("mask", "output"):
        return np.where(need, y, 0.0)
    if arm == "reverse":
        return np.where(need, y, -y)
    return y


def compare_ranks(view, op, S, subset, full, hidden, check):
    ids = np.flatnonzero(subset)
    flip = np.zeros(len(subset), bool)
    if len(ids):
        v0 = fusion.subset(view, ids)
        i, g0, _ = rank_values(v0, op, hidden[:, ids], S, check)
        j, g1, _ = rank_values(v0, op, full[:, ids], S, check)
        flip[ids] = (i != j) & (np.minimum(g0, g1) > 2.0e-12)
    return flip


predict_value = value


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
    early = act & t.active(prob, job.size)
    forecasts = predict_value(st[3], prob, loc, check)
    codes = strata(fee, fail, prob)
    groups = np.stack([match(scores, early, codes) for scores in forecasts])
    probe = copy(job)
    ctx, v, wt = s.finish(job, trained, st, np.where(act, loc, 3), False)
    np.testing.assert_array_equal(early, ctx[1] < 3)
    first = fast.read(fast.prepare(v, op, R, safe), wt, v, R)[0]
    req = dp.chance(seed, n)
    stamp = [start, now()]
    log, change, P, F, old, X, law2, held, observed_count, take0, bundle = collect(
        seed, k, arm, policy, v.u, link
    )
    book, _, orig, _, score = bundle
    read = log.refit if arm == "external" else log.fit
    prior = read()
    L, H, refs = tables(P, F, prior)
    initial = np.full(2 * n, not take0, bool)
    stamp.append(now())
    expanded = arm == "expanded"
    paths, open0 = c.dispatch(v, op, L, H, (old, old), initial, prob, expanded)
    allowed = req & t.active(prob, job.size) & ~act & open0
    stats = dp.probability(w, est, paths, fail)
    late, obs, second = dp.ask(
        seed, probe, allowed, fee, fail, stats, "pair", cal.regime(seed)
    )
    need = late < 3
    assert not (need & (ctx[1] < 3)).any()
    y = np.where(need, obs, ctx[2])
    combined = np.minimum(late, ctx[1])
    both = env.merge(coef, est, need)
    assert not np.any((combined == 3) & (y != 0))
    wt = m.weights(w, both, combined, y)
    del paths, stats
    stamp.append(now())
    choices = choose(ctx[3], model[0], v.u)
    pub = g.public(v)
    t0 = now()
    S = u.p.route(L, H, old)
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
    pick = initial.copy()
    ix = np.flatnonzero(req)
    cap = max(1, len(ix)) if expanded else 256
    blocks = [ix[pos : pos + cap] for pos in range(0, len(ix), cap)]
    original = actions.copy()
    active = req & (before != pub)
    oldstamp = snapshot(
        [log.events, log.count, book.log.y, book.log.C, orig[0], orig[1]]
    )

    def correct():
        begin = now()
        support = book.change(1, check)
        data = revise(
            seed,
            "expanded" if expanded else ("external" if arm == "external" else "memory"),
            policy,
            F,
            bundle,
            support,
            old,
            take0,
        )
        return support, data, now() - begin

    next_first, renewed, write_time = correct()
    timing = now()
    actions = proposal(
        v,
        op,
        wt,
        u.p.route(L, H, renewed[2]),
        refs,
        choices,
        active,
        original,
        expanded,
        check,
    )
    ids = np.flatnonzero(actions >= 0)
    kind = actions[ids]
    assert len(ids) == len(np.unique(ids // 2)) == int((original >= 0).sum())
    assert active[ids].all()
    selection = now() - timing
    observed = now()
    reply = probes.audit(ctx[3], ids, kind)
    response_time = now() - observed
    if arm in ("uniform", "negative"):
        renewed = revise(seed, arm, policy, F, bundle, next_first, old, take0)
    no, yes = [np.stack([p[j] for p in choices])[kind, ids] for j in (1, 2)]
    change_u = v.u.copy()
    change_u[ids] = np.where(reply, yes, no)
    full = wt
    use = select(arm, y, need)
    if use is not y:
        wt = m.weights(w, both, combined, use)
    records = []
    viewed = v._replace(u=change_u)
    stamp.append(now())
    history = []
    carry = np.zeros(len(req), bool)
    evaluated = 0
    for j in range(4):
        if j:
            if j == 2:
                support = book.change(j, check)
            for step in (3, 2, 1) if j == 2 else (1, 2, 3):
                d.edit(log, change, step, j == 2, j - 1)
            support = (
                next_first if j == 1 else (book.change(j, check) if j == 3 else support)
            )
            fit = read()
            L, H, refs = tables(P, F, fit)
        else:
            fit = prior
            support = orig
        if check:
            exact = log.refit()
            assert exact[0] == fit[0]
            np.testing.assert_allclose(fit[1], exact[1], rtol=0, atol=2e-12)
        out = first.copy()
        locked = np.zeros(len(req), bool)
        if j % 2:
            take, value, signal, local = (
                renewed
                if j == 1
                else revise(
                    seed,
                    "memory" if arm == "output" else arm,
                    policy,
                    F,
                    bundle,
                    support,
                    old,
                    take0,
                )
            )
            pick.fill(not take)
        else:
            take, value, signal, local = take0, score, old, old
        S = u.p.route(L, H, local)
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
            if arm == "output" and j % 2:
                base = layer.conditional(
                    vs, layer.factors(vs, op, full[:, ix]), S, lock
                )
            out[ix] = base
            locked[ix] = lock
        if j == 1 and link is not None and arm == "memory":
            hidden = m.weights(w, both, combined, select("mask", y, need))
            records = compare_ranks(viewed, op, S, req & early, full, hidden, check)
        if j == 0:
            carry = req & ((out == pub) | (before == pub))
        current = (
            out,
            locked,
            fit[0],
            np.array(fit[1]),
            oldstamp
            if j == 0
            else snapshot(
                [log.events, log.count, book.log.y, book.log.C, support[0], support[1]]
            ),
            snapshot([value, take, local, signal]),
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
        callsigns = np.zeros(len(req), int)
        callsigns[ids] = 1 + reply.astype(int)
        link.extend(
            [
                actions,
                callsigns,
                combined,
                y,
                need,
                req,
                first,
                before,
                history[0][1],
                history[1][1],
                carry,
                history[1][0],
                records,
                pub,
                early,
                groups,
                forecasts,
                codes,
                fee,
                fail,
            ]
        )
    if trace is not None:
        trace.extend(
            [evaluated, 12 * int(req.sum()), selection, write_time, response_time]
        )
    digest = snapshot(
        [
            initial,
            late,
            obs,
            pick,
            before,
            actions,
            reply,
            combined,
            y,
            use,
            wt,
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
    for it in rows.values():
        assert it[1][:6] == baseline[1][:6] and it[1][11:] == baseline[1][11:]
        assert it[1][-1] == 384 and it[1][5] <= it[1][4] and it[7][0] >= it[7][1]
        assert it[7][0] == baseline[7][0]
        np.testing.assert_array_equal(
            np.subtract(it[3], it[2]), np.subtract(it[4], it[5])
        )


def evidence(trace, obs):
    base = trace["memory"]
    mask = trace["mask"]
    req, flip, initial, groups, forecasts = (
        base[5],
        base[12],
        base[14],
        base[15],
        base[16],
    )
    win, tool, held = obs["memory"]
    old = obs["mask"][0]
    changed = base[11] != mask[11]
    assert not (changed & ~req).any()

    def report(region, score):
        flags = [
            region,
            region & req,
            region & req & tool,
            region & flip,
            region & flip & tool,
            region & changed,
            region & (base[9] != mask[9]),
        ]
        for scope in (~tool, tool, held):
            flags.extend([scope & region & win & ~old, scope & region & ~win & old])
        return [*[int(a.sum()) for a in flags], round(score[region].sum() * 1.0e9)]

    parts = []
    for labels, scores in zip(groups, forecasts, strict=True):
        parts.append([report(initial & (labels == z), scores) for z in (1, -1, 0)])
    return parts, report(~initial, forecasts[0])


def trial(seed, k, n, model):
    rows, obs, trace = {}, {}, {}
    for arm in CONTROLS:
        link = []
        detail = []
        rows[arm] = episode(seed, k, n, *model, arm, True, link=link, details=detail)[0]
        trace[arm] = link
        obs[arm] = detail
    audit(rows)
    base = trace["memory"]
    for data in trace.values():
        for j in (*range(8), 14, 15, 16, 17, 18, 19):
            np.testing.assert_array_equal(data[j], base[j])
    for j in (8, 9, 10):
        np.testing.assert_array_equal(trace["output"][j], trace["mask"][j])
    parts, peer = evidence(trace, obs)
    return {
        "paths": rows,
        "changes": {key: contrast(obs["memory"], v) for key, v in obs.items()},
        "groups": parts,
        "peers": peer,
    }


def batch(seed):
    fit = train(seed)
    model = unpack(fit["params"])
    data = [trial(seed + 100 * k, k, 256, model) for k in range(8)]
    return [data, fit["quality"], fit["params"][-1]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
