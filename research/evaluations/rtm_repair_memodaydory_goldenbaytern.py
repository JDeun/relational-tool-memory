"""Move paid probes to predicted nonpublic rank changes before observing the sign."""

import json
import subprocess
import sys
from copy import copy
from pathlib import Path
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
    forecast,
    fusion,
    g,
    gate,
    h,
    layer,
    m,
    peak,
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

SEEDS = range(236101001, 236101005)

CPU = range(236133001, 236133004)
SIZES = (256, 1024)
ARMS = ("memory", "direct", "expanded", "external", "mask", "type", "output")
CONTROLS = ARMS + ("reverse", "uniform", "negative")


def posterior(p, plus, minus):
    z = p * plus + (1 - p) * minus
    return p * plus / z


def rank_values(v, op, wt, S, check):
    pure = v._replace(u=np.ones_like(v.u))
    rows = fusion.aggregate(pure, op, wt, S.shape[1])
    matrix = rows[0] @ S[0] + rows[1] @ S[1]
    if check:
        test = layer.expand(
            pure, layer.factors(pure, op, wt), S, np.ones(len(v.u), bool)
        )
        np.testing.assert_allclose(test, matrix, atol=2.0e-12, rtol=0)
    matrix[np.arange(len(v.u)), g.public(v)] = -np.inf
    best = matrix.argmax(1)
    top = np.partition(matrix, -2, axis=1)[:, -2:]
    return best, top[:, 1] - top[:, 0], matrix


def select_pairs(value, ids, price):
    # Row-major order makes the lower coordinate, then lower input win exact ties.
    n = len(value)
    bypair = value.reshape(n // 2, 6)
    best = bypair.argmax(1)
    score = bypair.max(1)
    order = np.argsort(-score, kind="stable")
    allocate = order[score[order] > 0][: len(ids)]
    chosen = 2 * allocate + best[allocate] // 3
    extra = np.full(n, 3, int)
    extra[chosen] = best[allocate] % 3
    drop = np.isin(ids // 2, allocate)
    count = len(chosen) - int(drop.sum())
    free = np.flatnonzero(~drop)
    drop[free[np.argsort(price[free], kind="stable")[:count]]] = True
    assert (
        drop.sum() == len(chosen) and len(set(chosen // 2) & set(ids[~drop] // 2)) == 0
    )
    return drop, extra


def allocate(
    w, est, fail, v, op, wt, S, refs, ids, choices, kind, active, valid, check
):
    pool = np.flatnonzero(valid)
    value = np.zeros((len(active), 3))
    price = np.zeros(len(ids))
    branches = 0
    if len(pool):
        view = fusion.subset(v, pool)
        index = np.arange(len(pool))
        winner, margin, _ = rank_values(view, op, wt[:, pool], S, check)
        rows = dp.a.h.channel(w, est, "memory")
        for j in range(3):
            loc = np.full(len(active), j)
            total = np.zeros(len(pool))
            for sign in (-1, 1):
                weight = np.array(
                    dp.a.c.weights(rows, loc, np.full(len(active), sign))
                )[:, pool]
                mass = weight.sum(0) * 0.5
                total += mass
                assert np.all((mass > 0) & (mass < 1))
                top, gap, scores = rank_values(view, op, weight, S, check)
                ok = (winner != top) & (np.minimum(margin, gap) > 2.0e-12)
                branches += int(ok.sum())
                diff = scores[index, top] - scores[index, winner]
                value[pool, j] += (
                    (1 - fail[pool]) * view.u * mass * np.where(ok, diff, 0.0)
                )
            np.testing.assert_allclose(total, 1.0, atol=2.0e-12, rtol=0.0)
    if np.any(value) and len(ids):
        # Only the original type slots can lose a type check.
        index = np.flatnonzero(
            np.repeat(np.isin(np.arange(len(active) // 2), ids // 2), 2)
        )
        delta, mate = forecast(
            fusion.subset(v, index),
            op,
            wt[:, index],
            S,
            refs,
            active[index],
            fusion.slice_options(choices, index),
        )
        coord = np.searchsorted(index, ids)
        price = delta[kind, coord] * (1.0 + 2.0 * mate[coord])
    swap, extra = select_pairs(value, ids, price)
    more = [
        active.sum(),
        len(pool),
        branches,
        (value.max(1) > 0).sum(),
        (value.reshape(-1, 6).max(1) > 0).sum(),
        (~np.isin(np.flatnonzero(extra < 3) // 2, ids // 2)).sum(),
        np.sum((extra < 3) & np.isin(np.arange(len(active)), ids)),
    ]
    return swap, extra, np.asarray(more, dtype=int)


def ranks(v, op, wt, S, ids):
    if not len(ids):
        return np.empty((0, 2))
    sub = fusion.subset(v, ids)
    pure = sub._replace(u=np.ones_like(sub.u))
    matrix = fusion.aggregate(pure, op, wt[:, ids], S.shape[1])
    p = matrix[0] @ S[0] + matrix[1] @ S[1]
    exact = layer.expand(
        pure, layer.factors(pure, op, wt[:, ids]), S, np.ones(len(ids), bool)
    )
    np.testing.assert_allclose(p, exact, atol=2.0e-12, rtol=0.0)
    p[np.arange(len(ids)), g.public(sub)] = -np.inf
    top = p.argmax(1)
    a = p[np.arange(len(ids)), top]
    p[np.arange(len(ids)), top] = -np.inf
    gap = a - p.max(1)
    return np.column_stack([top, gap])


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
    wt = m.weights(w, env.merge(coef, est, need), combined, y)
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
    unused = combined[ids] == 3
    low = fee[ids] == 0.001
    valid = active & (combined == 3) & (fee == 0.001) & t.active(prob, job.size)
    available = valid[ids]
    if arm == "type":
        swap = np.zeros(len(ids), bool)
        extra = np.full(len(req), 3, int)
        more = np.zeros(7, int)
    else:
        swap, extra, more = allocate(
            w,
            est,
            fail,
            v,
            op,
            wt,
            u.p.route(L, H, renewed[2]),
            refs,
            ids,
            choices,
            kind,
            active,
            valid,
            check,
        )
    where = np.flatnonzero(extra < 3)
    assert valid[where].all()
    assert not ((combined < 3) & (extra < 3)).any()
    assert len(ids) == len(ids[~swap]) + len(where)
    assert np.isclose(fee[where].sum(), 0.001 * len(where))
    selection = now() - timing
    observed = now()
    reply = probes.audit(ctx[3], ids[~swap], kind[~swap])
    sign = np.zeros(len(req))
    if len(where):
        answer = env.delayed(
            copy(probe), extra, 0.52 * cal.regime(seed), 0.65 * cal.regime(seed)
        )
        lost = np.random.default_rng(seed + 9000).random(len(req)) < fail
        sign[where] = np.where(lost[where], 0.0, answer[where])
    response_time = now() - observed
    if arm in ("uniform", "negative"):
        renewed = revise(seed, arm, policy, F, bundle, next_first, old, take0)
    no, yes = [
        np.stack([p[j] for p in choices])[kind[~swap], ids[~swap]] for j in (1, 2)
    ]
    change_u = v.u.copy()
    change_u[ids[~swap]] = np.where(reply, yes, no)
    lived = sign != 0
    after = np.minimum(combined, extra)
    audit_y = np.where(lived, -sign if arm == "reverse" else sign, y)
    post = (
        m.weights(w, env.merge(coef, est, need | lived), after, audit_y)
        if len(where)
        else wt
    )
    if check:
        np.testing.assert_allclose(wt[:, ~lived], post[:, ~lived], atol=1.0e-13, rtol=0)
        np.testing.assert_array_equal(change_u[where], v.u[where])
    raw = wt
    if arm not in ("mask", "output"):
        wt = post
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
                    vs, layer.factors(vs, op, post[:, ix]), S, lock
                )
            out[ix] = base
            locked[ix] = lock
        if j == 1 and link is not None and arm == "memory":
            records = [ranks(viewed, op, mass, S, where) for mass in (raw, wt)]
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
        callsigns[ids[~swap]] = 1 + reply.astype(int)
        link.extend(
            [
                actions,
                callsigns,
                extra,
                sign,
                before,
                history[1][0],
                history[1][1],
                pub,
                req,
                history[0][0],
                history[0][1],
                records,
                ids,
                unused,
                low,
                available,
                more,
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
            extra,
            sign,
            post,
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
            (kind[~swap] == 0).sum(),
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


def trial(seed, k, n, model):
    rows, obs, trace = {}, {}, {}
    for arm in CONTROLS:
        link = []
        detail = []
        rows[arm] = episode(seed, k, n, *model, arm, True, link=link, details=detail)[0]
        obs[arm] = detail
        trace[arm] = link
    audit(rows)
    base = trace["memory"]
    for key, data in trace.items():
        for j in (0, 4, 7, 8, 12, 13, 14, 15):
            np.testing.assert_array_equal(data[j], base[j])
        if key != "type":
            for j in (1, 2, 3):
                np.testing.assert_array_equal(data[j], base[j])
        else:
            a = base[1] != 0
            np.testing.assert_array_equal(data[1][a], base[1][a])
    for j in (6, 9, 10):
        np.testing.assert_array_equal(trace["mask"][j], trace["output"][j])
    (
        _action,
        _reply,
        extra,
        sign,
        _before,
        out,
        lock,
        pub,
        _req,
        _,
        _,
        records,
        ids,
        unused,
        low,
        available,
        more,
    ) = base
    idx = np.flatnonzero(extra < 3)
    yes = sign[idx] != 0
    old, new = records
    strict = (new[:, 0] != old[:, 0]) & (np.minimum(new[:, 1], old[:, 1]) > 2.0e-12)
    ties = np.minimum(new[:, 1], old[:, 1]) <= 2.0e-12
    assert not (strict & ~yes).any()
    mask = trace["mask"][5]
    other = trace["type"][5]
    peer = idx ^ 1
    moved = mask[idx] != out[idx]
    switch = moved & (mask[idx] != pub[idx]) & (out[idx] != pub[idx])
    assert np.all(~switch | strict | ties)
    signal, tool, held = obs["memory"]
    ignored = obs["mask"][0]
    win = signal[idx] & ~ignored[idx]
    lost = ~signal[idx] & ignored[idx]
    changed = out != mask
    no_touch = (extra == 3) & (extra[np.arange(len(extra)) ^ 1] == 3)
    assert not changed[no_touch].any()
    assert not changed[idx[~yes]].any()
    numbers = [
        len(ids),
        (~unused).sum(),
        (unused & ~low).sum(),
        (unused & low & ~available).sum(),
        available.sum(),
        len(idx),
        yes.sum(),
        strict.sum(),
        ties.sum(),
        moved.sum(),
        switch.sum(),
        changed[peer].sum(),
        (other[idx] != out[idx]).sum(),
        tool[idx].sum(),
        (strict & tool[idx]).sum(),
        (win & strict & tool[idx]).sum(),
        (lost & strict & tool[idx]).sum(),
        (strict & ~moved).sum(),
        (switch & win).sum(),
        (switch & lost).sum(),
        (lock[idx] != trace["mask"][6][idx]).sum(),
        *[(extra[idx] == j).sum() for j in range(3)],
        (held[idx] & strict).sum(),
        (trace["output"][5] != out).sum(),
    ]
    return {
        "paths": rows,
        "changes": {key: contrast(obs["memory"], v) for key, v in obs.items()},
        "versus_none": {key: contrast(v, obs["mask"]) for key, v in obs.items()},
        "counts": [int(x) for x in numbers],
        "capacity": more.tolist(),
    }


def batch(seed):
    fit = train(seed)
    model = unpack(fit["params"])
    data = [trial(seed + 100 * k, k, 256, model) for k in range(8)]
    return [data, fit["quality"], fit["params"][-1]]


def study(seeds):
    return [batch(s) for s in seeds]


def worker(seed, n, arm):
    before = peak()
    start = now()
    model = unpack(json.load(sys.stdin))
    prepared = now()
    rows = []
    diag = []
    for k in range(8):
        clock = []
        rows.append(episode(seed + 100 * k, k, n, *model, arm, trace=clock))
        diag.append(clock)
    end = now()
    return {
        "seed": seed,
        "n": n,
        "arm": arm,
        "before": before,
        "peak": peak(),
        "total": end - start,
        "prepare": prepared - start,
        "rows": rows,
        "diag": diag,
    }


def child(*args, data=None):
    return json.loads(
        subprocess.check_output(
            [sys.executable, __file__, *map(str, args)], input=json.dumps(data).encode()
        )
    )


def schedule():
    for j, seed in enumerate(CPU):
        for pos, n in enumerate(SIZES):
            for i in range(len(ARMS)):
                yield seed, n, ARMS[(i + 2 * j + pos) % len(ARMS)]


def measure():
    trained = {}
    out = []
    for seed, n, arm in schedule():
        if seed not in trained:
            trained[seed] = child("train", seed)
        model = trained[seed]
        r = child("worker", seed, n, arm, data=model["params"])
        r["training"] = {k: v for k, v in model.items() if k != "params"}
        out.append(r)
    verify(out)
    return out


def verify(rows):
    assert [(r["seed"], r["n"], r["arm"]) for r in rows] == list(schedule())
    for r in rows:
        assert len(r["rows"]) == len(r["diag"]) == 8
        assert r["total"] >= r["prepare"] + sum(sum(t) for _, t in r["rows"])
        assert r["peak"] >= r["before"] > 0 and r["prepare"] > 0
        t = r["training"]
        assert t["peak"] >= t["before"] > 0 and t["fit"] >= t["setup"] > 0
        assert len(t["quality"]) == 16
        for (it, parts), info in zip(r["rows"], r["diag"], strict=True):
            assert (
                len(parts) == 9
                and min(parts) > 0
                and len(info) == 10
                and sum(info[7:]) <= parts[3]
            )
            assert (
                info[1] <= info[0] <= parts[3]
                and info[2] <= parts[1]
                and min(info) >= 0
            )
            assert info[5] <= info[6] == 24 * it[1][4]
            if r["arm"] == "expanded":
                assert info[5] == info[6]
            assert len(it[0]) == 64 and len(it[1]) == 13 and it[1][-1] == 384
            assert (
                it[1][4] <= r["n"]
                and it[1][5] <= it[1][4]
                and it[1][0] + it[1][1] <= 2 * r["n"]
            )
            assert it[7][0] >= it[7][1]
            assert [sum(z[j] for z in it[6]) for j in range(4)] == [
                2 * r["n"],
                sum(it[2][:2]),
                sum(it[4][:2]),
                sum(it[5][:2]),
            ]
            assert [right - left for left, right in zip(it[2], it[3], strict=True)] == [
                plus - minus for plus, minus in zip(it[4], it[5], strict=True)
            ]
    for seed in CPU:
        for n in SIZES:
            bundle = [r for r in rows if (r["n"], r["seed"]) == (n, seed)]
            assert len(bundle) == len(ARMS)
            for i in range(8):
                result = {r["arm"]: r["rows"][i][0] for r in bundle}
                for key in ("direct", "expanded", "external"):
                    assert result["memory"] == result[key]
                for item in result.values():
                    assert item[1][:6] == result["memory"][1][:6]
                    assert item[1][11:] == result["memory"][1][11:]


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        out = study(SEEDS)
    elif args[0] == "train":
        out = train(int(args[1]))
    elif args[0] == "worker":
        out = worker(int(args[1]), int(args[2]), args[3])
    elif args == ["measure"]:
        out = measure()
    elif args[0] == "verify":
        verify(json.loads(Path(args[1]).read_text()))
        out = "verified"
    else:
        raise ValueError("unknown mode")
    print(json.dumps(out, sort_keys=True, allow_nan=False))
