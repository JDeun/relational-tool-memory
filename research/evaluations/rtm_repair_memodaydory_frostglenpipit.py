"""Reassign matched early inputs and revise the historical direction prior."""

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
from rtm_repair_memodaydory_goldenbaytern import rank_values

SEEDS = range(238101001, 238101005)

CPU = range(238133001, 238133004)
SIZES = (256, 1024)
ARMS = ("memory", "direct", "expanded", "external", "old", "weak", "output")
OPEN = ("free_new", "free_old")
CONTROLS = ARMS + (
    "mask",
    "reverse",
    "uniform",
    "negative",
    "erase",
    "weak_copy",
    "erase_copy",
    *OPEN,
)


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


def allocate(initial, candidates, code, score):
    selected = np.zeros_like(initial)
    for bucket in np.unique(code[initial]):
        pool = np.flatnonzero(candidates & (code == bucket))
        quota = int(initial[pool].sum())
        order = np.lexsort((~initial[pool], -score[pool]))
        selected[pool[order[:quota]]] = True
    assert np.array_equal(np.sort(code[initial]), np.sort(code[selected]))
    assert score[selected].sum() + 1.0e-10 >= score[initial].sum()
    return selected


def prior_change(weight, prior, dispute, alpha):
    # Keep the likelihood ratio on the observed input; change only prior odds.
    out = weight.copy()
    old = prior[dispute]
    assert ((old > 0) & (old < 1)).all()
    new = old + alpha * (0.55 - old)
    out[0, dispute] *= new / old
    out[1, dispute] *= (1.0 - new) / (1.0 - old)
    return out


def charges(link):
    kind, _, act, _, need = link[:5]
    fee, fail = link[18:20]
    return [
        int(((act < 3) & (need == late) & (fee == price) & (fail == loss)).sum())
        for late in (False, True)
        for price in (0.001, 0.008)
        for loss in (0.0, 0.2)
    ] + [int((kind >= 0).sum())]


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
    candidates = t.active(prob, job.size)
    initial_plan = act & candidates
    forecasts = predict_value(st[3], prob, loc, check)
    codes = strata(fee, fail, prob)
    revised = allocate(initial_plan, candidates, codes, forecasts[0])
    early = initial_plan if arm in ("old", "free_old") else revised
    act = early
    blocked = early if arm in OPEN else initial_plan | revised
    groups = (
        np.stack([match(scores, early, codes) for scores in forecasts])
        if link is not None
        else None
    )
    probe = copy(job)
    ctx, v, wt = s.finish(job, trained, st, np.where(act, loc, 3), False)
    if check:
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
    allowed = req & t.active(prob, job.size) & ~blocked & open0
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
    if arm not in OPEN:
        limit = min(n // 16, int(active.reshape(-1, 2).any(1).sum()))
        original.fill(-1)
        original[: 2 * limit : 2] = 0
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
    raw = wt
    prior_direction = 0.55 + 0.45 * st[3][0]
    post = full[0] / full.sum(0)
    dispute = early & req & ((post - 0.5) * (prior_direction - 0.5) < 0)
    alpha = {"weak": 0.5, "weak_copy": 0.5, "erase": 1.0, "erase_copy": 1.0}.get(
        arm, 0.0
    )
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
        wt = (
            prior_change(raw, prior_direction, dispute, alpha)
            if alpha and j % 2
            else raw
        )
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
            snapshot([value, take, local, signal, wt]),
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
                dispute,
            ]
        )
    if trace is not None:
        trace.extend(
            [evaluated, 12 * int(req.sum()), selection, write_time, response_time]
        )
    digest = snapshot(
        [
            initial,
            first,
            early,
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
            raw,
            change_u,
            carry,
            *[item[i] for item in history for i in (0, 1, 2, 4)],
        ]
    )
    initial_target = h.target(job, seed, law)
    if link is not None:
        link.append(first == initial_target)
    target = np.where(req, h.target(job, seed + 12000, law2), initial_target)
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
        assert it[1][0] == baseline[1][0] and it[1][4] == baseline[1][4]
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
    for key, data in trace.items():
        for j in (5, 16, 17, 18, 19):
            np.testing.assert_array_equal(data[j], base[j])
        if key not in ("old", *OPEN):
            for j in (*range(8), 14, 15, 20, 21):
                np.testing.assert_array_equal(data[j], base[j])
    assert rows["weak"] == rows["weak_copy"] and rows["erase"] == rows["erase_copy"]
    for j in (8, 9, 10):
        np.testing.assert_array_equal(trace["output"][j], trace["mask"][j])
    parts, peer = evidence(trace, obs)
    summary = []
    for new, old in (("memory", "old"), OPEN):
        a, b = trace[new], trace[old]
        early = a[14] & b[14]
        late = a[4] & b[4] & (a[2] == b[2])
        final = (a[0] >= 0) & (a[0] == b[0])
        np.testing.assert_array_equal(a[2][early], b[2][early])
        np.testing.assert_array_equal(a[3][late | early], b[3][late | early])
        np.testing.assert_array_equal(a[1][final], b[1][final])
        moved = a[14] & ~b[14]
        lost = b[14] & ~a[14]
        assert np.array_equal(np.sort(a[17][moved]), np.sort(b[17][lost]))
        assert not (a[4] & a[14]).any() and not (b[4] & b[14]).any()
        number = [
            moved.sum(),
            (moved & a[5]).sum(),
            (lost & a[5]).sum(),
            (a[6] != b[6]).sum(),
            (a[11] != b[11]).sum(),
            (a[9] != b[9]).sum(),
            (a[4] != b[4]).sum(),
            ((a[0] >= 0) & ~final).sum(),
            round(1e9 * (a[16][0][moved].sum() - a[16][0][lost].sum())),
            a[20].sum(),
            (a[11] != trace["weak"][11]).sum(),
            (a[11] != trace["erase"][11]).sum(),
        ]
        summary.append(
            [
                charges(a),
                charges(b),
                [int(v) for v in number],
                q.hits(a[21]),
                q.hits(b[21]),
                contrast(obs[new], obs[old]),
            ]
        )
    return {
        "acquisition": summary,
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
                for arm, item in result.items():
                    if arm == "old":
                        continue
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
