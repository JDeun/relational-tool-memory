"""Combine paired predictions under a shared history hypothesis and certify row pruning."""

import json
import subprocess
import sys
from copy import copy
from pathlib import Path
from time import perf_counter_ns as now
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_winterbrookfinch as generator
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
from rtm_repair_memodaydory_granitepondtern import fresh
from rtm_repair_memodaydory_kestrelmeadowjay import peers, update
from rtm_repair_memodaydory_sunsetbirchtern import safe_switch


def stable_plan(stats, allowed, fee):
    r, p, v = stats
    peer = np.arange(len(r)) ^ 1
    delta = (p * v).sum(2) - r[:, None]
    best = delta.max(1)
    ix = (delta >= best[:, None] - 1.0e-12).argmax(1)
    extra = np.where(
        allowed[peer, None, None],
        np.maximum(0.0, v * best[peer, None, None] - fee[peer, None, None]),
        0.0,
    )
    net = (p * (v * r[peer, None, None] + extra)).sum(2) - fee[:, None]
    net[~allowed] = -np.inf
    gain = net.reshape(-1, 6)
    choice = (gain >= gain.max(1, keepdims=True) - 1.0e-12).argmax(1)
    first = np.repeat(gain.max(1) > r[::2] * r[1::2] + 1.0e-12, 2) & (
        np.arange(len(r)) % 2 == np.repeat(choice // 3, 2)
    )
    return np.where(first, np.repeat(choice % 3, 2), 3), (v, best, ix)


def late_calls(seed, probe, allowed, fee, fail, stats, filtered, change, check):
    first, policy = stable_plan(stats, allowed, fee)
    stable = safe_switch(first, allowed, fee, policy)
    miss = np.random.default_rng(seed + 9000).random(len(first)) < fail
    sign = cal.regime(seed)

    def run(where):
        if not (where < 3).any():
            return np.zeros(len(where))
        result = env.delayed(copy(probe), where, 0.52 * sign, 0.65 * sign)
        return np.where(miss, 0.0, result)

    if filtered is not None:
        r, p, v = filtered
        gain = (p * v).sum(2) - r[:, None]
        pick = (gain >= gain.max(1, keepdims=True) - 1.0e-12).argmax(1)

        def choose(loc, can):
            delta = gain.max(1) - gain[np.arange(len(loc)), np.minimum(loc, 2)]
            return np.where((loc < 3) & can & (delta > 1.0e-12), pick, loc)

    revised = choose(first, stable) if change and filtered is not None else first
    response = run(revised)
    second = dp.follow(first, response, allowed, fee, policy)
    if check:
        changed = first != revised
        assert stable[changed].all()
        for value in (-1.0, 0.0, 1.0):
            possible = dp.follow(
                first, np.where(changed, value, response), allowed, fee, policy
            )
            np.testing.assert_array_equal(possible, second)
    tail = choose(second, True) if change and filtered is not None else second
    assert not ((revised < 3) & (tail < 3)).any()
    act = np.minimum(revised, tail)
    old = np.minimum(first, second)
    assert not ((act < 3) & ~allowed).any()
    assert np.array_equal(act < 3, old < 3)
    return act, response + run(tail), int((tail < 3).sum()), old, stable & (first < 3)


SEEDS = range(240301001, 240301005)
CPU = range(240333001, 240333004)
SIZES = (256, 1024)
ARMS = ("memory", "direct", "expanded", "external", "old", "factor", "output")
CONTROLS = ARMS + (
    "hold",
    "action",
    "readout",
    "mask",
    "reverse",
    "uniform",
    "negative",
    "zero",
    "opposite",
)


def shifted(seed, k):
    return int(fresh(seed - 100 * k, 55).permutation(4)[k // 2]) if k % 2 else 4


def environment(seed, k, n):
    calls = []

    def draw(rng, m, h, L=16, flip=False):
        assert L == 16 and not flip and m == 2 * n
        initial = rng.integers(2, size=m)
        probs = np.full((L, 1), h, dtype=float)
        probs[-1] = (h, 1.0 - h, 0.25 * h + 0.75 * (1.0 - h), 0.5, h)[shifted(seed, k)]
        moves = rng.random((L, m)) < probs
        calls.append(h)
        return np.bitwise_xor.accumulate(np.vstack([initial, moves]), axis=0)

    with patch.object(generator, "switched", draw):
        job = d.new_job(seed, k, n)
    assert calls == [job.h] and job.h == (0.02 if k % 2 else 0.5)
    return job


def shared_map(pos, neg, pi, locks, pub, dense=False):
    # Normalize before restricting the support, preserving the original probability tolerance.
    assert (pos >= 0).all() and (neg >= 0).all() and ((0 <= pi) & (pi <= 1)).all()
    d = pos.shape[-1]
    x, y = pos[::2], pos[1::2]
    z, w = neg[::2], neg[1::2]
    norm = pi * x.sum(1) * y.sum(1) + (1.0 - pi) * z.sum(1) * w.sum(1)
    assert (norm > 0).all()
    a = x * (pi / norm)[:, None]
    b = z * ((1.0 - pi) / norm)[:, None]
    free = (~locks[:, None]) | (pub[:, None] == np.arange(d))
    left, right = free[::2], free[1::2]
    if dense:
        results = []
        for i in range(0, len(x), 8):
            ix = slice(i, i + 8)
            scores = a[ix, :, None] * y[ix, None, :] + b[ix, :, None] * w[ix, None, :]
            scores[~(left[ix, :, None] & right[ix, None, :])] = -np.inf
            scores = scores.reshape(len(scores), -1)
            best = (scores >= scores.max(1, keepdims=True) - 1.0e-12).argmax(1)
            results.append(np.column_stack(divmod(best, d)))
        return np.concatenate(results).ravel(), len(x) * d
    bound1 = a * np.where(right, y, 0.0).max(1)[:, None]
    bound2 = b * np.where(right, w, 0.0).max(1)[:, None]
    # Each term can attain its individual maximum at an admissible partner.
    low = np.where(left, np.maximum(bound1, bound2), 0.0).max(1)
    pair, row = np.nonzero(left & ((bound1 + bound2) >= low[:, None] - 2.0e-12))
    scores = a[pair, row, None] * y[pair] + b[pair, row, None] * w[pair]
    scores[~right[pair]] = -np.inf
    peaks = np.full(len(x), -np.inf)
    np.maximum.at(peaks, pair, scores.max(1))
    assert np.isfinite(peaks).all()
    ok = scores >= peaks[pair, None] - 1.0e-12
    win = np.full(len(x), len(pair))
    np.minimum.at(win, pair, np.where(ok.any(1), np.arange(len(pair)), len(pair)))
    assert (win < len(pair)).all()
    return np.column_stack((row[win], ok[win].argmax(1))).ravel(), len(pair)


def pair_update(v, op, S, raw, inv, scale, lock, base, dense, check):
    active = ~(lock[::2] & lock[1::2])
    ids = np.flatnonzero(np.repeat(active, 2))
    if not len(ids):
        return [0] * 5
    vs = fusion.subset(v, ids)
    proj = h.project(vs, op, S)
    pi = 0.5 * (1.0 + scale[ids[::2]])

    def mix(arg):
        return dp.a.c.mix(proj, arg[:, ids])

    plus, minus = mix(raw), mix(inv)
    held = lock[ids]
    pub = g.public(vs)
    ans, rows = shared_map(plus, minus, pi, held, pub, dense)
    if check:
        exact, _ = shared_map(plus, minus, pi, held, pub, True)
        np.testing.assert_array_equal(ans, exact)
        mf = np.repeat(pi, 2)[:, None]
        independent = mf * plus + (1.0 - mf) * minus
        ref, _ = shared_map(independent, independent, pi, held, pub, False)
        np.testing.assert_array_equal(base[ids], ref)
        np.testing.assert_array_equal(ans[held], pub[held])
    diff = base[ids] != ans
    base[ids] = ans
    return [
        len(ids) // 2,
        rows,
        len(pi) * S.shape[-1],
        int(diff.sum()),
        int(diff.reshape(-1, 2).any(1).sum()),
    ]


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
    job = environment(seed, k, n)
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
    act = blocked = early
    probe = copy(job)
    ctx, v, wt = s.finish(job, trained, st, np.where(act, loc, 3), False)
    if check:
        np.testing.assert_array_equal(early, ctx[1] < 3)
    first = fast.read(fast.prepare(v, op, R, safe), wt, v, R)[0]
    req = dp.chance(seed, n)
    stamp = [start, now()]
    log, change, P, F, old, X, law2, held, observed_count, take0, bundle = collect(
        seed, k, "external" if arm == "external" else "memory", policy, v.u, link
    )
    book, _, orig, _, score = bundle
    read = log.refit if arm == "external" else log.fit
    prior = log.fit()
    if arm == "external":
        refit = read()
        assert refit[0] == prior[0]
        np.testing.assert_allclose(prior[1], refit[1], rtol=0, atol=2.0e-12)
    L, H, refs = tables(P, F, prior)
    initial = np.full(2 * n, not take0, bool)
    stamp.append(now())
    expanded = arm == "expanded"
    paths, open0 = c.dispatch(v, op, L, H, (old, old), initial, prob, False)
    if arm == "external":
        # Use the same full refit for the initial state and its rollback.
        prior = refit
        L, H, refs = tables(P, F, prior)
    allowed = req & t.active(prob, job.size) & ~blocked & open0
    begin = now()
    scale, llr = (
        peers(w, coef, ctx[1], ctx[2], early, check)
        if arm != "old"
        else (np.ones_like(w.d), 0.0)
    )
    peer_time = now() - begin
    change_input = arm not in ("old", "hold", "readout")
    stats = dp.probability(w, est, paths, fail)
    next_stats = None
    if change_input and (w.d != 0).any() and allowed.any():
        next_stats = dp.probability(w._replace(d=w.d * scale), est, paths, fail)
    late, obs, second, planned, safe_first = late_calls(
        seed, probe, allowed, fee, fail, stats, next_stats, change_input, check
    )
    early_wt = np.asarray(wt)
    need = late < 3
    assert not (need & (ctx[1] < 3)).any()
    y = np.where(need, obs, ctx[2])
    combined = np.minimum(late, ctx[1])
    both = env.merge(coef, est, need)
    assert not np.any((combined == 3) & (y != 0))
    observed_wt = m.weights(w, both, combined, y)
    wt = early_wt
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
            "external" if arm == "external" else "memory",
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
    full = wt = observed_wt
    raw = wt
    prior_direction = 0.55 + 0.45 * st[3][0]
    post = full[0] / full.sum(0)
    available = early & req
    dispute = available & ((post - 0.5) * (prior_direction - 0.5) < 0)
    diagnostics = []
    targets = req & (w.d != 0)
    if link is not None:
        i = np.arange(len(y))
        mv, pp, qq = st[3]
        pp, qq = pp[loc, i], qq[loc, i]
        residual = 0.45 * y * (qq - mv * pp) / (1.0 + y * pp)
        np.testing.assert_allclose(
            post[early], (prior_direction + residual)[early], rtol=0, atol=2.0e-12
        )
        diagnostics = [
            available,
            available & (pp * y < 0),
            available & ((prior_direction - 0.5) * residual < 0),
            dispute,
            available & (abs(w.d) < 0.5),
            available & (w.d == 0),
        ]

    viewed = v._replace(u=change_u)
    stamp.append(now())
    history = []
    carry = np.zeros(len(req), bool)
    evaluated = 0
    executed = np.zeros(5, dtype=int)
    joint = arm in (
        "memory",
        "direct",
        "expanded",
        "external",
        "hold",
        "output",
        "readout",
    ) and np.any(w.d)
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
        wt = raw
        if j % 2:
            revised = update(
                "old" if arm == "action" else arm,
                w,
                both,
                combined,
                y,
                raw,
                prior_direction,
                dispute,
                available,
                early,
                req,
                carry,
                scale,
                check,
            )
            if arm not in ("output", "readout"):
                wt = revised
        if j % 2 and joint:
            inverse = m.weights(w._replace(d=-w.d), both, combined, y)
        out = first.copy()
        locked = np.zeros(len(req), bool)
        if j % 2:
            take, value, signal, local = (
                renewed
                if j == 1
                else revise(
                    seed,
                    "memory" if arm in ("output", "expanded") else arm,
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
            if arm in ("output", "readout") and j % 2:
                base = layer.conditional(
                    vs, layer.factors(vs, op, revised[:, ix]), S, lock
                )
            if j % 2 and joint:
                counted = pair_update(
                    vs,
                    op,
                    S,
                    raw[:, ix],
                    inverse[:, ix],
                    scale[ix],
                    lock,
                    base,
                    expanded,
                    check,
                )
                if j == 1:
                    executed += counted
            out[ix] = base
            locked[ix] = lock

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
            ), (
                arm,
                j,
                [
                    k
                    for k, (a, b0) in enumerate(
                        zip(history[j - 2], current, strict=True)
                    )
                    if not np.array_equal(a, b0)
                ],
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
                dispute,
                pub,
                early,
                full,
                prior_direction,
                diagnostics,
                targets,
                scale,
                llr,
                planned,
                safe_first,
                executed,
            ]
        )
    if trace is not None:
        trace.extend(
            [
                evaluated,
                12 * int(req.sum()),
                selection,
                write_time,
                response_time,
                peer_time,
                *executed.tolist(),
            ]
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
            wt,
            raw,
            change_u,
            carry,
            *[item[i] for item in history for i in (0, 1, 2, 4)],
        ]
    )
    initial_target = h.target(job, seed, law)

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


def trial(seed, k, n, model):
    rows, obs, trace = {}, {}, {}
    for arm in CONTROLS:
        link = []
        detail = []
        rows[arm] = episode(seed, k, n, *model, arm, True, link=link, details=detail)[0]
        trace[arm] = link
        obs[arm] = detail
    audit(rows)
    base = trace["old"]
    new = trace["memory"]
    for key, data in trace.items():
        same = base if key in ("old", "hold", "readout") else new
        for j in (0, 1, 4, 5, 6, 7, 12, 13, 14, 16, 17, 18, 21, 22):
            np.testing.assert_array_equal(data[j], base[j], err_msg=f"{key} field {j}")
        for j in (2, 3, 8, 10, 15):
            np.testing.assert_array_equal(data[j], same[j])
        assert rows[key][1][:8] == rows["old"][1][:8]
        assert rows[key][2] == rows["old" if same is base else "memory"][2]
        if key != "old":
            np.testing.assert_array_equal(data[19], new[19])
    np.testing.assert_array_equal(trace["output"][9], trace["action"][9])
    np.testing.assert_array_equal(trace["readout"][9], base[9])
    np.testing.assert_array_equal(base[2][base[4]], base[21][base[4]])
    different = base[2] != new[2]
    np.testing.assert_array_equal(base[3][~different], new[3][~different])
    assert not (different & ~base[4]).any()
    impact = np.repeat(different.reshape(-1, 2).any(1), 2)
    assert np.array_equal(trace["hold"][11][~impact], new[11][~impact])
    assert np.array_equal(trace["action"][11][~impact], base[11][~impact])

    def count(*v):
        return [int(x.sum()) for x in v]

    switching = count(
        base[4],
        base[22],
        different,
        different & (new[3] != base[3]),
        different & (new[3] == 0),
        impact[::2],
        new[11] != trace["hold"][11],
        new[9] != trace["hold"][9],
        new[10] != trace["hold"][10],
        trace["action"][11] != base[11],
        different & base[22],
        new[11] != trace["output"][11],
        different & obs["old"][1],
        different & obs["old"][2],
    )
    stats = {}
    for arm, z in trace.items():
        changed = z[11] != base[11]
        mask = base[5]
        stats[arm] = count(
            mask,
            mask & base[10],
            mask & base[9],
            base[9] & ~z[9],
            z[9] & ~base[9],
            changed,
            changed & ~mask,
            changed & obs["old"][1],
            changed.reshape(-1, 2).any(1),
            mask[::2],
            mask[::2] & base[10][::2] & base[10][1::2],
        )
        assert not (changed & ~mask).any()
    learned = new
    q0 = learned[19]
    swapped = shifted(seed, k)
    work = new[23].tolist()
    assert work[0] <= work[1] <= work[2]
    assert trace["expanded"][23][1] == work[2]
    assert np.array_equal(trace["factor"][9], new[9])
    edits = new[11] != trace["factor"][11]
    assert [int(edits.sum()), int(edits.reshape(-1, 2).any(1).sum())] == work[3:]
    if k % 2 == 0:
        assert np.all(q0 == 0.0) and learned[20] == 0.0
        np.testing.assert_array_equal(learned[11], base[11])
    partition = []
    for subset in (
        base[5] & base[14],
        base[5] & base[4],
        base[5] & ~base[14] & ~base[4],
        ~base[5],
    ):
        right, tool, reserved = obs["memory"]
        prior = obs["old"][0]
        partition.append(
            count(
                subset,
                subset & (base[11] != learned[11]),
                subset & right & ~prior,
                subset & prior & ~right,
                subset & tool,
                subset & tool & right & ~prior,
                subset & tool & prior & ~right,
                subset & reserved & right & ~prior,
                subset & reserved & prior & ~right,
            )
        )
    support = count(
        q0[::2] > 0, q0[::2] < 0, q0[::2] == 0, abs(q0[::2]) > 0.9, base[18]
    )
    detector = [
        int(swapped),
        int(np.sign(learned[20])),
        round(learned[20] * 1e6),
        *support,
    ]
    return {
        "work": work,
        "detector": detector,
        "partition": partition,
        "paths": rows,
        "switching": switching,
        "modifications": stats,
        "changes": {key: contrast(obs["memory"], v) for key, v in obs.items()},
        "versus_old": {key: contrast(v, obs["old"]) for key, v in obs.items()},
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
                and len(info) == 16
                and sum(info[7:10]) <= parts[3]
                and info[10] <= parts[2]
            )
            assert (
                info[11] <= info[12] <= info[13]
                and info[15] <= info[14] <= 2 * info[15]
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
                        assert item[1][:8] == result["memory"][1][:8]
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
