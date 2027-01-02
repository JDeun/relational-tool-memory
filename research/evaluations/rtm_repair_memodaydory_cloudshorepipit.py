"""Resolve local source reversals and global changes before computing a new direction."""

import json
import subprocess
import sys
from copy import copy
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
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
from rtm_repair_memodaydory_mistpinejay import GRID, environment
from rtm_repair_memodaydory_shoremistpipit import late_calls

SEEDS = range(243101001, 243101005)
CPU = range(243133001, 243133004)
SIZES = (256, 1024)
ARMS = ("memory", "direct", "expanded", "external", "old", "shared", "rebuild")
CONTROLS = ARMS + ("local", "factor", "hold", "action", "output", "zero", "opposite")
SIGNS = np.where(np.arange(4)[:, None] == np.arange(1, 4), -1.0, 1.0)
PRIOR = np.log(np.array([0.5, 1 / 6, 1 / 6, 1 / 6]))


def shifted(seed, k):
    return int(fresh(seed - 100 * k, 61).permutation(4)[k // 2]) if k % 2 else 4


def fault(seed, k):
    # Only the simulated instrument and the post hoc scorer use this assignment.
    rng = fresh(seed - 100 * k, 62)
    choices = [
        rng.permutation([0, 0, *rng.choice([1, 2, 3], 2, replace=False)])
        for _ in range(2)
    ]
    return int(choices[k % 2][k // 2])


def sensor(job, seed, k):
    damaged = fault(seed, k)

    def ask(loc):
        obs = copy(job).ask(loc)
        if damaged:
            obs[loc == damaged - 1] *= -1.0
        return obs

    return ask


def source_log(pos, neg, source, reply):
    ix = np.flatnonzero(source < 3)
    label = source[ix]
    hi, lo = pos[1][label, ix], neg[1][label, ix]
    mean = (hi[:, None] + lo[:, None] + (hi - lo)[:, None] * GRID) / 2
    parts = np.log1p(
        reply[ix, None, None] * mean[:, :, None] * SIGNS[:, label].T[:, None, :]
    )
    assert np.isfinite(parts).all()
    return ix, label, parts


def assemble(label, parts):
    state = np.zeros((3, 5, 4))
    np.add.at(state, label, parts)
    return state


def normalize(logits):
    top = logits.max()
    terms = np.exp(logits - top)
    total = terms.sum()
    return terms / total, float(np.log(total) + top)


def posterior(state, arm="memory"):
    logits = state.sum(0) + PRIOR[None, :] - np.log(5.0)
    if arm == "shared":
        logits[:, 1:] = -np.inf
    if arm in ("local", "zero", "opposite"):
        index = {"local": 4, "zero": 2, "opposite": 0}[arm]
        logits[np.arange(5) != index] = -np.inf
    return normalize(logits)[0]


def predictive(before, after):
    def score(state):
        z = state.sum(0)
        return np.array([normalize(z + PRIOR[None, :])[1], normalize(z[:, 0])[1]])

    return score(after) - score(before)


def contract(pos, neg, post, arm):
    mean = GRID @ post.sum(1)
    sign = post.sum(0) @ SIGNS
    cross = GRID @ post @ SIGNS
    if arm == "factor":
        cross = mean * sign

    def mix(hi, lo):
        return 0.5 * ((hi + lo) * sign[:, None] + (hi - lo) * cross[:, None])

    return (pos[0] * mean, mix(pos[1], neg[1]), mix(pos[2], neg[2]))


def enumerate_states(pos, neg, post):
    out = [np.zeros_like(x) for x in pos]
    for i, r in enumerate(GRID):
        for j, sign in enumerate(SIGNS):
            for idx, (hi, lo) in enumerate(zip(pos, neg, strict=True)):
                value = ((1 + r) * hi + (1 - r) * lo) * 0.5
                out[idx] += post[i, j] * (value if idx == 0 else value * sign[:, None])
    return tuple(out)


def direction(rows, act, reply):
    return np.asarray(s.a.c.weights(rows, np.minimum(act, 2), reply))


def waves(job, seed, k, trained, st, early, arm, check, inspect):
    w, prob, prior, pos, loc = st
    prefix = np.arange(len(loc)) // 2 % 2 == 0
    ask = sensor(job, seed, k)
    if arm == "old":
        act = np.where(early, loc, 3)
        y = ask(act)
        x = job.reveal()
        v = s.view(x, prob, prior)
        wt = direction(pos, act, y)
        return (w, act, y, x), v, wt, wt, pos, np.ones_like(w.d), 0, []
    front = np.where(early & prefix, loc, 3)
    obs = ask(front)
    start = now()
    neg = s.a.h.channel(w._replace(d=-w.d), trained[0], "memory")
    ix, label, parts = source_log(pos, neg, front, obs)
    state = assemble(label, parts)
    full = posterior(state)
    if check and len(label):
        j = label[0]
        left = state.copy()
        left[j] -= parts[0]
        restored = assemble(label[1:], parts[1:])
        np.testing.assert_allclose(left, restored, atol=1e-11, rtol=0)
        np.testing.assert_array_equal(left[np.arange(3) != j], state[np.arange(3) != j])
        np.testing.assert_array_equal(assemble(label, parts), state)
        np.testing.assert_allclose(
            posterior(left), posterior(restored), atol=1e-11, rtol=0
        )
    policy = contract(pos, neg, full, "memory")
    if arm in ("old", "hold"):
        choice = loc
    else:
        choice = s.i.m.b.pick(s.d.score(policy, prob, prior, trained[1][2].kernel))
    post = (
        posterior(state, arm)
        if arm in ("shared", "local", "zero", "opposite")
        else full
    )
    mean = GRID @ post.sum(1)
    scale = np.where(prefix, 1.0, mean)
    if arm == "expanded":
        mixed = enumerate_states(pos, neg, post)
    elif arm == "direct":
        # Apply a two-row transform to the direction and response endpoints.
        g0 = post.sum(0) @ SIGNS
        g1 = (GRID @ post) @ SIGNS
        mixed = (
            pos[0] * mean,
            *[
                0.5 * ((g0 + g1)[:, None] * x + (g0 - g1)[:, None] * z)
                for x, z in zip(pos[1:], neg[1:], strict=True)
            ],
        )
    else:
        mixed = (
            policy
            if arm not in ("factor", "shared", "local", "zero", "opposite")
            else contract(pos, neg, post, arm)
        )
    if check and arm != "factor":
        for x, z in zip(mixed, enumerate_states(pos, neg, post), strict=True):
            np.testing.assert_allclose(x, z, atol=2e-12, rtol=0)
    elapsed = now() - start
    back = np.where(early & ~prefix, choice, 3)
    assert not ((front < 3) & (back < 3)).any()
    y = obs + ask(back)
    act = np.minimum(front, back)
    x = job.reveal()
    v = s.view(x, prob, prior)
    channels = tuple(
        np.where(prefix, left, right) for left, right in zip(pos, mixed, strict=True)
    )
    if arm in ("action", "old"):
        channels = pos
        scale = np.ones_like(scale)
    wt = direction(channels, act, y)
    assert (wt >= -1.0e-12).all()
    initial = direction(pos, act, y) if arm == "output" else wt
    diag = []
    if inspect:
        a0 = ix < len(front) // 2
        before = assemble(label[a0], parts[a0])
        p = full.sum(0)
        diag = [
            int(p.argmax()),
            round(float(p[0]) * 1e6),
            int(a0.sum()),
            int((~a0).sum()),
            *[round(float(x) * 1e6) for x in predictive(before, state)],
            *[int((label == j).sum()) for j in range(3)],
        ]
    return (w, act, y, x), v, initial, wt, channels, scale, elapsed, diag


def follow_mass(w, both, need, combined, y, scale, stored, channels, arm, check):
    # The late sensor is independent of the fault in the first instrument.
    base = stored.copy()
    ids = np.flatnonzero(need)
    if len(ids):
        z = type(w.z)(*(field[..., ids] for field in w.z))
        subset = w._replace(z=z, d=w.d[ids] * scale[ids])
        base[:, ids] = m.weights(subset, both[:, :, ids], combined[ids], y[ids])
    if check or arm == "rebuild":
        later = s.a.h.channel(w._replace(d=w.d * scale), both, "memory")
        total = tuple(
            np.where(need, x, z) for x, z in zip(later, channels, strict=True)
        )
        ref = direction(total, combined, y)
        if check:
            np.testing.assert_allclose(base, ref, atol=2e-12, rtol=0)
            np.testing.assert_array_equal(base[:, ~need], stored[:, ~need])
        if arm == "rebuild":
            return ref
    return base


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
    ctx, v, wt, stored, channels, scale, front_cost, source_diag = waves(
        job, seed, k, trained, st, early, arm, check, link is not None
    )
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
    stats = dp.probability(w, est, paths, fail)
    late, obs, second, planned, safe_first = late_calls(
        seed, probe, allowed, fee, fail, stats, None, False, check
    )
    early_wt = m.weights(w, coef, ctx[1], np.zeros_like(ctx[2]))
    need = late < 3
    assert not (need & (ctx[1] < 3)).any()
    y = np.where(need, obs, ctx[2])
    combined = np.minimum(late, ctx[1])
    both = env.merge(coef, est, need)
    assert not np.any((combined == 3) & (y != 0))
    observed_wt = m.weights(w, both, combined, y)
    start_update = now()
    revised = follow_mass(
        w, both, need, combined, y, scale, stored, channels, arm, check
    )
    peer_time = now() - start_update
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
    viewed = v._replace(u=change_u)
    stamp.append(now())
    history = []
    carry = np.zeros(len(req), bool)
    evaluated = 0
    executed = np.array(
        [
            int(need.sum()),
            len(req),
            int((ctx[1] < 3).sum()),
            int((req & ~need).sum()),
            int(front_cost),
        ]
    )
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
        wt = revised if j % 2 and arm != "output" else raw
        out = first.copy()
        locked = np.zeros(len(req), bool)
        if j % 2:
            take, value, signal, local = (
                renewed
                if j == 1
                else revise(
                    seed,
                    arm if arm in ("uniform", "negative", "external") else "memory",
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
                source_diag,
                pub,
                early,
                full,
                scale,
                stored,
                revised,
                scale,
                planned,
                safe_first,
                front_cost,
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
        details.extend([final, group, reserved, first == initial_target])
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


def trial(seed, k, n, model, arms=CONTROLS, run=episode, assign=shifted):
    rows, obs, trace = {}, {}, {}
    for arm in arms:
        link, detail = [], []
        rows[arm] = run(
            seed,
            k,
            n,
            *model,
            arm,
            arm in ("memory", "direct", "rebuild"),
            link=link,
            details=detail,
        )[0]
        trace[arm], obs[arm] = link, detail
    audit(rows)
    base, new = trace["old"], trace["memory"]
    prefix = np.arange(n * 2) // 2 % 2 == 0
    req = new[5]
    assert np.array_equal(req[::2], req[1::2])
    assert rows["memory"] == rows["rebuild"]
    for arm, z in trace.items():
        for j in (0, 1, 4, 5, 7, 13, 14, 21):
            np.testing.assert_array_equal(z[j], base[j], err_msg=f"{arm} shared {j}")
        assert rows[arm][1][:8] == rows["old"][1][:8]
        assert rows[arm][1][11:] == rows["old"][1][11:]
        same = base if arm in ("hold", "old") else new
        for j in (2, 3, 8, 10, 15):
            np.testing.assert_array_equal(z[j], same[j])
        diff = z[2] != base[2]
        assert not (diff & (~new[14] | prefix)).any()
        np.testing.assert_array_equal(z[3][~diff], base[3][~diff])
        np.testing.assert_array_equal(z[6][prefix], base[6][prefix])
        np.testing.assert_array_equal(z[11][~req], z[6][~req])
        if arm in ("direct", "expanded", "external", "rebuild"):
            for j in (17, 18):
                np.testing.assert_allclose(z[j], new[j], atol=2e-12, rtol=0)
    np.testing.assert_array_equal(trace["output"][9], trace["action"][9])

    def counts(*x):
        return [int(v.sum()) for v in x]

    def difference(arm, mask, first):
        x = 3 if first else 0
        i = 6 if first else 11
        aa, bb = obs["memory"][x], obs[arm][x]
        keep = np.repeat(mask, 2)
        group = obs[arm][1]
        left = aa[keep]
        right = bb[keep]
        paired = left.reshape(-1, 2).all(1)
        other = right.reshape(-1, 2).all(1)
        return [
            int(mask.sum()),
            *q.hits(left),
            *q.hits(right),
            *counts(
                keep & (trace[arm][i] != new[i]),
                paired & ~other,
                other & ~paired,
                keep & aa & ~bb & ~group,
                keep & bb & ~aa & ~group,
                keep & aa & ~bb & group,
                keep & bb & ~aa & group,
            ),
        ]

    phases = {}
    switches = {}
    for key, z in trace.items():
        phases[key] = [
            difference(key, mask, early)
            for mask, early in (
                (np.ones(n, bool), True),
                (~req[::2], False),
                (req[::2], False),
                (prefix[::2], True),
                (~prefix[::2], True),
            )
        ]
        diff = z[2] != new[2]
        switches[key] = counts(
            new[14],
            new[4],
            prefix & diff,
            ~prefix & diff,
            z[3] != new[3],
            z[6] != new[6],
            z[11] != new[11],
            (z[11] != new[11]) & ~req,
            z[9] != new[9],
            z[10] != new[10],
        )
    z = new[19][~prefix]
    truth = fault(seed, k)
    assert sum(new[12][6:]) == sum(new[12][2:4])
    return {
        "work": new[23][:4].tolist(),
        "regime": assign(seed, k),
        "paths": rows,
        "phases": phases,
        "switches": switches,
        "channel": [
            round(float(t) * 1e6) for t in (z.mean(), (z**2).mean(), z.mean(), z.std())
        ],
        "fault": [truth, *new[12]],
        "changes": {key: contrast(obs["memory"][:3], v[:3]) for key, v in obs.items()},
        "versus_old": {key: contrast(v[:3], obs["old"][:3]) for key, v in obs.items()},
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
                info[11] == it[1][1]
                and info[12] == 2 * r["n"]
                and info[13] == it[1][0]
                and info[14] == 2 * it[1][4] - info[11]
                and info[15] <= parts[0]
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
