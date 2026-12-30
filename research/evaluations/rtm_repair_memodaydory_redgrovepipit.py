"""Separate paid early and delayed signs from downstream protection."""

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

SEEDS = range(236901001, 236901005)

ARMS = ("memory", "direct", "expanded", "external", "mask", "early", "delay")
CONTROLS = ARMS + (
    "fixed_mask",
    "fixed_early",
    "fixed_delay",
    "output",
    "reverse",
    "uniform",
    "negative",
)


def select(arm, y, need):
    name = arm.removeprefix("fixed_")
    if name in ("mask", "output"):
        return np.zeros_like(y)
    if name == "early":
        return np.where(need, 0.0, y)
    if name == "delay":
        return np.where(need, y, 0.0)
    if name == "reverse":
        return -y
    return y


def diagnostic_groups(view, op, S, act, w, coef, need, fail, req, observed, check):
    # Audit after the action set and type updates are fixed. No scored targets here.
    ids = np.flatnonzero(req & (act < 3))
    if not len(ids):
        return np.zeros(len(req), int), np.zeros(len(req), bool)
    vs = fusion.subset(view, ids)
    ix = np.arange(len(ids))
    old = m.weights(w, coef, act, np.zeros(len(req)))[:, ids]
    m0 = dp.a.h.channel(w, coef, "memory")[0][ids]
    np.testing.assert_allclose(
        old, np.stack([0.55 + 0.45 * m0, 0.45 * (1.0 - m0)]), atol=1.0e-13, rtol=0.0
    )
    base, gap, _ = rank_values(vs, op, old, S, check)
    rows = fusion.aggregate(vs, op, old, S.shape[1])
    ends = []
    for side in (0, 1):
        mass = rows[side] @ S[side]
        mass[ix, g.public(vs)] = -np.inf
        ends.append(mass.argmax(1))
    same = ends[0] == ends[1]
    net = np.zeros(len(ids))
    total = np.zeros(len(ids))
    for sign in (-1, 1):
        wt = m.weights(w, coef, act, np.full(len(req), sign))[:, ids]
        prob = wt.sum(0) * 0.5
        total += prob
        label, lead, score = rank_values(vs, op, wt, S, check)
        ok = (base != label) & (np.minimum(gap, lead) > 2.0e-12)
        assert not (same & ok).any()
        net += prob * vs.u * np.where(ok, score[ix, label] - score[ix, base], 0.0)
    np.testing.assert_allclose(total, 1.0, atol=1.0e-12, rtol=0.0)
    net *= np.where(need[ids], 1 - fail[ids], 1.0)
    pred = np.zeros(len(req), int)
    pred[ids] = np.where(same, 1, np.where(net > 0, 3, 2))
    switched = np.zeros(len(req), bool)
    actual, lead, _ = rank_values(vs, op, observed[:, ids], S, check)
    switched[ids] = (base != actual) & (np.minimum(gap, lead) > 2.0e-12)
    assert np.all(pred[switched] == 3)
    return pred, switched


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
    anchor=None,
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
            if arm.startswith("fixed_"):
                lock = anchor[8 + j % 2][ix]
                base = layer.conditional(vs, z, S, lock)
            if arm == "output" and j % 2:
                base = layer.conditional(
                    vs, layer.factors(vs, op, full[:, ix]), S, lock
                )
            out[ix] = base
            locked[ix] = lock
        if j == 1 and link is not None and arm == "memory":
            records = diagnostic_groups(
                viewed, op, S, combined, w, both, need, fail, req, full, check
            )
        if j == 0:
            carry = (
                anchor[10]
                if arm.startswith("fixed_")
                else req & ((out == pub) | (before == pub))
            )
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


def vector(correct):
    x, y = correct.astype(int).reshape(-1, 2).T
    return np.stack([x, y, x * y], axis=1)


def effects(obs, trace, keys):
    z, e, d0, m0 = [vector(obs[key][0]) for key in keys]
    interaction = m0 - e - d0 + z
    x, y = interaction[:, :2].T
    cross = (e[:, 0] - z[:, 0]) * (d0[:, 1] - z[:, 1]) + (e[:, 1] - z[:, 1]) * (
        d0[:, 0] - z[:, 0]
    )
    independent = (x == 0) & (y == 0)
    np.testing.assert_array_equal(interaction[independent, 2], cross[independent])
    base = trace[keys[-1]]
    early, delay = onsets(base)
    early_change = trace[keys[1]][11] != trace[keys[0]][11]
    delay_change = trace[keys[2]][11] != trace[keys[0]][11]
    touched = np.repeat((early | delay).reshape(-1, 2).any(1), 2)
    for key in keys:
        assert not ((trace[key][11] != base[11]) & ~touched).any()
    other = [
        int((early_change & ~early).sum()),
        int((delay_change & ~delay).sum()),
        int(((trace[keys[0]][11] != base[11]) & ~(early | delay)).sum()),
        int((~independent).sum()),
        int((cross != 0).sum()),
    ]
    return [
        (e - z).sum(0).tolist(),
        (d0 - z).sum(0).tolist(),
        interaction.sum(0).tolist(),
        (m0 - z).sum(0).tolist(),
        np.abs(interaction).sum(0).tolist(),
        other,
    ]


def onsets(base):
    act, y, need, req = base[2:6]
    active = (act < 3) & (y != 0) & req
    return active & ~need, active & need


def breakdown(obs, trace):
    base = trace["memory"]
    pred, switch = base[12]
    act, y, _need, req = base[2:6]
    truth, tool, held = obs["memory"]
    mask, fix = obs["mask"][0], obs["fixed_mask"][0]

    def report(flag):
        delta = base[11] != trace["mask"][11]
        counts = [
            flag,
            switch & flag,
            delta & flag,
            (base[9] != trace["mask"][9]) & flag,
            flag & tool,
            flag & tool & switch,
            flag & held,
        ]
        for other in (fix, mask):
            for scope in (~tool, tool, held):
                counts.extend(
                    [flag & scope & truth & ~other, flag & scope & ~truth & other]
                )
        return [int(t.sum()) for t in counts]

    flags = [req & (act == 3), req & (act < 3) & (y == 0)]
    for kind in onsets(base):
        flags.extend([kind & (pred == j) for j in (1, 2, 3)])
    assert np.array_equal(np.stack(flags).sum(0), req)
    return [report(flag) for flag in flags]


def trial(seed, k, n, model):
    rows, obs, trace = {}, {}, {}
    for arm in CONTROLS:
        link = []
        detail = []
        rows[arm] = episode(
            seed,
            k,
            n,
            *model,
            arm,
            True,
            link=link,
            details=detail,
            anchor=trace.get("memory"),
        )[0]
        obs[arm] = detail
        trace[arm] = link
    audit(rows)
    base = trace["memory"]
    for key, data in trace.items():
        for j in range(8):
            np.testing.assert_array_equal(data[j], base[j])
        if key.startswith("fixed_"):
            for j in (8, 9, 10):
                np.testing.assert_array_equal(data[j], base[j])
    for j in (8, 9, 10):
        np.testing.assert_array_equal(trace["output"][j], trace["mask"][j])
    return {
        "paths": rows,
        "changes": {key: contrast(obs["memory"], v) for key, v in obs.items()},
        "attribution": [
            effects(
                obs,
                trace,
                [prefix + k for k in ("mask", "early", "delay")] + ["memory"],
            )
            for prefix in ("fixed_", "")
        ],
        "partition": breakdown(obs, trace),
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
