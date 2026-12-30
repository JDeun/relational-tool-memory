"""Estimate transfer strength from peers and contract the joint using two moments."""

import json
from copy import copy
from time import perf_counter_ns as now
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_winterbrookfinch as generator
from rtm_repair_memodaydory_fieldashswift import (
    c,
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
from rtm_repair_memodaydory_granitepondtern import fresh
from rtm_repair_memodaydory_kestrelmeadowjay import peers, update
from rtm_repair_memodaydory_shoremistpipit import late_calls, pair_update

SEEDS = range(240901001, 240901005)
CONTROLS = (
    "memory",
    "direct",
    "expanded",
    "external",
    "old",
    "binary",
    "factor",
    "output",
    "mask",
    "reverse",
    "uniform",
    "negative",
    "zero",
    "opposite",
)


def shifted(seed, k):
    return int(fresh(seed - 100 * k, 56).permutation(4)[k // 2]) if k % 2 else 4


def environment(seed, k, n, assign=shifted):
    calls = []

    def draw(rng, m, h, L=16, flip=False):
        assert L == 16 and not flip and m == 2 * n
        initial = rng.integers(2, size=m)
        probs = np.full((L, 1), h, dtype=float)
        probs[-1] = (h, 1.0 - h, 0.25 * h + 0.75 * (1.0 - h), 0.5, h)[assign(seed, k)]
        moves = rng.random((L, m)) < probs
        calls.append(h)
        return np.bitwise_xor.accumulate(np.vstack([initial, moves]), axis=0)

    with patch.object(generator, "switched", draw):
        job = d.new_job(seed, k, n)
    assert calls == [job.h] and job.h == (0.02 if k % 2 else 0.5)
    return job


GRID = np.linspace(-1.0, 1.0, 5)


def leave_pair(positive, negative, use, grid=GRID, check=False):
    # Sum only realized, selected likelihoods. Remove both coordinates at once.
    ll = np.zeros((len(use), len(grid)))
    alpha = (1 + grid) / 2
    ll[use] = np.log(positive[use, None] * alpha + negative[use, None] * (1 - alpha))
    pairs = ll.reshape(-1, 2, len(grid)).sum(1)
    logs = np.zeros_like(pairs)
    logs[1:] = pairs[:-1].cumsum(0)
    logs[:-1] += pairs[:0:-1].cumsum(0)[::-1]
    if check:
        for i in {0, len(pairs) // 2, len(pairs) - 1}:
            np.testing.assert_allclose(
                logs[i], np.delete(pairs, i, 0).sum(0), atol=2e-10, rtol=0
            )
    post = np.exp(logs - logs.max(1, keepdims=True))
    post /= post.sum(1, keepdims=True)
    return np.repeat(post @ grid, 2), np.repeat(post @ (grid * grid), 2)


def moments(w, coef, act, y, use, binary=False, check=False):
    if not np.any(w.d):
        return np.zeros_like(w.d), np.full_like(w.d, 1.0 if binary else 0.5)
    p, n = (m.weights(w._replace(d=w.d * r), coef, act, y).sum(0) for r in (1.0, -1.0))
    out = leave_pair(p, n, use, GRID[::4] if binary else GRID, check)
    if check and binary:
        same, _ = peers(w, coef, act, y, use, True)
        np.testing.assert_allclose(out[0], same, atol=2e-10, rtol=0)
    return out


def nodes(mean, square):
    assert np.all((mean**2 <= square + 1e-12) & (square <= 1 + 1e-12) & (square >= 0))
    b = np.sqrt(np.minimum(square, 1.0))
    return (1.0 + b) * 0.5, np.clip(
        np.divide(mean, b, out=np.zeros_like(mean), where=b > 0), -1.0, 1.0
    )


def observe(job, trained, st, early, arm, check):
    ctx, v, wt = s.finish(job, trained, st, np.where(early, st[4], 3), False)
    return ctx, v, wt, early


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
    intake=observe,
    assign=shifted,
):
    start = now()
    job = environment(seed, k, n, assign)
    coef, model = trained
    op = model[2]
    est, theta, choose = settings[k]
    fee, fail = m.prices(seed, n)
    R, law = m.table(seed, k)
    st = s.start(job, trained)
    w, prob, _, _, _loc = st
    safe = fast.certificate(prob, R)
    act = gate.decide(st, safe, fee, fail, theta)
    early = act & t.active(prob, job.size)
    blocked = early
    probe = copy(job)
    ctx, v, wt, use = intake(job, trained, st, early, arm, check)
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
    if arm in ("old", "action"):
        scale = square = np.ones_like(w.d)
    else:
        scale, square = moments(w, coef, ctx[1], ctx[2], use, arm == "binary", check)
    peer_time = now() - begin
    stats = dp.probability(w, est, paths, fail)
    late, obs, second, planned, safe_first = late_calls(
        seed, probe, allowed, fee, fail, stats, None, False, check
    )
    early_wt = (
        np.asarray(wt)
        if intake is observe
        else m.weights(w, coef, ctx[1], np.zeros_like(ctx[2]))
    )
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
    if expanded:
        allow = req
        before, ids, aa, _ = fusion.reference(v, op, wt, S, refs, allow, choices)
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
        idx = np.minimum(ctx[1], 2)
        pp, qq = pp[idx, i], qq[idx, i]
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
        "binary",
        "backward",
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
            if arm != "output":
                wt = revised
        if j % 2 and joint:
            inverse = m.weights(w._replace(d=-w.d), both, combined, y)
            alpha, scaled = nodes(scale, square)
            high = alpha * raw + (1.0 - alpha) * inverse
            low = (1.0 - alpha) * raw + alpha * inverse
            if check:
                for r, mass in ((2 * alpha - 1, high), (1 - 2 * alpha, low)):
                    direct = m.weights(w._replace(d=w.d * r), both, combined, y)
                    np.testing.assert_allclose(mass, direct, atol=2e-12, rtol=0)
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
            if arm == "output" and j % 2:
                base = layer.conditional(
                    vs, layer.factors(vs, op, revised[:, ix]), S, lock
                )
            if j % 2 and joint:
                counted = pair_update(
                    vs,
                    op,
                    S,
                    high[:, ix],
                    low[:, ix],
                    scaled[ix],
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
                square,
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


def trial(seed, k, n, model, arms=CONTROLS, intake=observe, assign=shifted):
    rows, obs, trace = {}, {}, {}
    for arm in arms:
        link, detail = [], []
        rows[arm] = episode(
            seed,
            k,
            n,
            *model,
            arm,
            True,
            link=link,
            details=detail,
            intake=intake,
            assign=assign,
        )[0]
        trace[arm], obs[arm] = link, detail
    audit(rows)
    base, new = trace["old"], trace["memory"]
    for arm, z in trace.items():
        same = (
            base
            if arm in ("old", "hold")
            else trace["backward"]
            if arm == "backward"
            else new
        )
        for j in (0, 1, 4, 5, 7, 13, 14, 16, 18, 21, 22):
            np.testing.assert_array_equal(z[j], base[j], err_msg=f"{arm} field {j}")
        for j in (2, 3, 6, 8, 10, 12, 15):
            np.testing.assert_array_equal(z[j], same[j])
        assert rows[arm][1][:8] == rows["old"][1][:8]
        assert rows[arm][1][11:] == rows["old"][1][11:]
        if arm not in ("old", "action", "binary", "backward"):
            np.testing.assert_array_equal(z[19], new[19])
            np.testing.assert_array_equal(z[20], new[20])
    np.testing.assert_array_equal(trace["output"][9], trace.get("action", base)[9])
    np.testing.assert_array_equal(trace["factor"][9], new[9])
    work = new[23].tolist()
    assert work[0] <= work[1] <= work[2] and trace["expanded"][23][1] == work[2]
    edit = new[11] != trace["factor"][11]
    assert [int(edit.sum()), int(edit.reshape(-1, 2).any(1).sum())] == work[3:]
    switched = assign(seed, k)

    def calibration(z):
        mu, second = z[19][::2], z[20][::2]
        truth = (1.0, -1.0, -0.5, 0.0, 0.0)[switched]
        assert (second + 1e-12 >= mu**2).all()
        return [
            round(float(x) * 1e6)
            for x in (
                mu.mean(),
                second.mean(),
                abs(mu - truth).mean(),
                ((mu - truth) ** 2).mean(),
            )
        ] + [int((abs(mu) > 0.9).sum())]

    def counts(*x):
        return [int(v.sum()) for v in x]

    switching = []
    for arm in ("memory", "backward") if "backward" in trace else ("memory",):
        z = trace[arm]
        diff = z[2] != base[2]
        assert not (diff & ~base[14]).any()
        assert np.array_equal(z[3][~diff], base[3][~diff])
        if intake is observe:
            assert not diff.any()
        else:
            half = np.arange(n * 2) // 2 % 2 == (0 if arm == "memory" else 1)
            assert not (diff & half).any()
            if arm == "memory":
                impact = np.repeat(diff.reshape(-1, 2).any(1), 2)
                np.testing.assert_array_equal(
                    z[11][~impact], trace["hold"][11][~impact]
                )
                np.testing.assert_array_equal(
                    trace["action"][11][~impact], base[11][~impact]
                )
        comparator = trace["hold"] if arm == "memory" and "hold" in trace else base
        switching.append(
            counts(
                base[14],
                base[4],
                diff,
                diff & (z[3] != base[3]),
                z[6] != base[6],
                z[11] != comparator[11],
                diff & obs[arm][1],
                diff & obs[arm][2],
                z[9] != comparator[9],
                z[10] != comparator[10],
            )
        )
    if not k % 2:
        assert not new[19].any()
        np.testing.assert_array_equal(new[11], base[11])
    return {
        "work": work,
        "regime": switched,
        "calibration": {key: calibration(trace[key]) for key in ("memory", "binary")},
        "paths": rows,
        "switching": switching,
        "modifications": {
            key: counts(z[11] != new[11], z[9] != new[9], (z[11] != new[11]) & ~new[5])
            for key, z in trace.items()
        },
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


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
