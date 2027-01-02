"""Retest a potentially repaired source before revising relation channels."""

import json
from copy import copy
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


def normalize(logits):
    top = logits.max()
    terms = np.exp(logits - top)
    total = terms.sum()
    return terms / total, float(np.log(total) + top)


def direction(rows, act, reply):
    return np.asarray(s.a.c.weights(rows, np.minimum(act, 2), reply))


SEEDS = range(243901001, 243901005)
CONTROLS = (
    "memory",
    "direct",
    "expanded",
    "external",
    "old",
    "shared",
    "rebuild",
    "roundrobin",
    "normal",
    "stale",
    "persistent",
    "known",
    "guard",
    "action",
    "output",
    "zero",
    "opposite",
)
MODES = np.r_[0, np.repeat(np.arange(1, 4), 3)]
SOURCES = np.r_[0, np.tile(np.arange(1, 4), 3)]
MATCH = SOURCES[:, None] == np.arange(1, 4)
FRONT = np.where(MATCH, np.where(MODES[:, None] == 2, -0.5, -1.0), 1.0)
BACK = np.where((MODES == 3)[:, None], 1.0, FRONT)


def shifted(seed, k):
    return int(fresh(seed - 100 * k, 63).permutation(4)[k // 2]) if k % 2 else 4


def assignment(seed, k, child=64):
    rng = fresh(seed - 100 * k, child)
    groups = []
    for _ in range(2):
        groups.append(
            rng.permutation(np.r_[0, 3 * np.arange(3) + rng.permutation([1, 2, 3])])
        )
    return int(groups[k % 2][k // 2])


def instrument(job, seed, k, n, child=64):
    hidden = assignment(seed, k, child)
    mode, source = MODES[hidden], SOURCES[hidden]
    prefix = np.arange(n) // 2 % 2 == 0
    flip = {
        0: np.zeros(n, bool),
        1: np.ones(n, bool),
        2: fresh(seed, child + 1).random(n) < 0.75,
        3: prefix,
    }[mode]

    def ask(act):
        obs = copy(job).ask(act)
        obs[(act == source - 1) & flip] *= -1.0
        return obs

    return ask


def prior(normal=0.5):
    return np.log(np.r_[normal, np.full(9, (1 - normal) / 9)])[None, :] - np.log(5.0)


def distribution(log, arm):
    score = log + prior(0.25 if arm == "known" else 0.5)
    if arm == "persistent":
        score[:, 4:] = -np.inf
        score[:, 1:4] += np.log(3.0)
    if arm == "shared":
        score[:, 1:] = -np.inf
    if arm in ("zero", "opposite"):
        score[np.arange(5) != (2 if arm == "zero" else 0)] = -np.inf
    return normalize(score)[0]


def response(pos, neg, idx, act):
    sel = act[idx], idx
    hi, lo = pos[1][sel], neg[1][sel]
    return (hi[:, None] + lo[:, None] + (hi - lo)[:, None] * GRID) * 0.5


def ledger(pos, neg, act, y, sign, check, external=False):
    ids = np.flatnonzero(act < 3)
    keys = act[ids]
    mu = response(pos, neg, ids, act)
    parts = np.log1p((y[ids, None] * mu)[:, :, None] * sign[:, keys].T[:, None, :])
    assert np.isfinite(parts).all()
    state = np.zeros((3, 5, 10))
    np.add.at(state, keys, parts)
    if check and len(ids):
        j = keys[0]
        left = state.copy()
        left[j] -= parts[0]
        ref = np.zeros_like(state)
        np.add.at(ref, keys[1:], parts[1:])
        np.testing.assert_allclose(left, ref, atol=2e-11, rtol=0)
        np.testing.assert_array_equal(left[np.arange(3) != j], state[np.arange(3) != j])
        np.testing.assert_allclose(
            distribution(left.sum(0), "memory"),
            distribution(ref.sum(0), "memory"),
            atol=2e-11,
            rtol=0,
        )
        left[j] += parts[0]
        np.testing.assert_allclose(left, state, atol=2e-11, rtol=0)
    if external:
        ref = np.array([parts[keys == j].sum(0) for j in range(3)])
        np.testing.assert_allclose(ref, state, atol=2e-11, rtol=0)
        state = ref
    return state, np.bincount(keys, minlength=3).tolist()


def entropy(mu):
    p = np.clip((mu + 1) * 0.5, 1e-15, 1.0 - 1e-15)
    return -(p * np.log(p) + (1 - p) * np.log1p(-p))


def information(pos, neg, ix, post):
    high, low = pos[1][:, ix], neg[1][:, ix]
    value = ((high + low)[:, :, None] + (high - low)[:, :, None] * GRID) * 0.5
    mu = value[:, :, :, None] * BACK.T[:, None, None, :]
    gain = entropy((mu * post).sum((2, 3))) - (entropy(mu) * post).sum((2, 3))
    assert (gain >= -1e-12).all()
    return gain


def channels(pos, neg, post, arm, check):
    mean = GRID @ post.sum(1)
    sign = post.sum(0) @ BACK
    cross = GRID @ post @ BACK

    def combine(x, z):
        if arm == "direct":
            return 0.5 * ((sign + cross)[:, None] * x + (sign - cross)[:, None] * z)
        return 0.5 * ((x + z) * sign[:, None] + (x - z) * cross[:, None])

    short = (
        pos[0] * mean,
        *[combine(x, z) for x, z in zip(pos[1:], neg[1:], strict=True)],
    )
    if check or arm == "expanded":
        dense = [np.zeros_like(x) for x in pos]
        for i, r in enumerate(GRID):
            for j, sgn in enumerate(BACK):
                for a, (x, z) in enumerate(zip(pos, neg, strict=True)):
                    d = ((1 + r) * x + (1 - r) * z) * 0.5
                    dense[a] += post[i, j] * (d if not a else d * sgn[:, None])
        for x, z in zip(dense, short, strict=True):
            np.testing.assert_allclose(x, z, atol=2e-12, rtol=0)
        if arm == "expanded":
            return tuple(dense), mean
    return short, mean


def scorelog(post, state):
    top = state.max()
    return float(np.log(np.sum(post * np.exp(state - top))) + top)


def findings(p, q0, other, apply, counts, asked, held):
    def summary(x):
        mass = x.sum(0)
        src = np.bincount(SOURCES, weights=mass, minlength=4)
        live = np.bincount(np.where(MODES == 3, 0, SOURCES), weights=mass, minlength=4)
        return [
            int(src.argmax()),
            int(mass.argmax()),
            int(live.argmax()),
            round(float(mass[7:].sum()) * 1e6),
        ]

    forecasts = [round(scorelog(x, held) * 1e6) for x in (q0, p, other, apply)]
    return [summary(p), summary(q0), counts, asked, forecasts]


def waves(job, seed, k, trained, st, early, arm, check, inspect, child=64, agent=None):
    w, prob, prior0, pos, loc = st
    N = len(loc)
    index = np.arange(N)
    prefix = index // 2 % 2 == 0
    pilot = (~prefix) & (index < N // 4)
    target = ~(prefix | pilot)
    ask = instrument(job, seed, k, N, child)
    if arm == "old":
        act = np.where(early, loc, 3)
        y = ask(act)
        x = job.reveal()
        wt = direction(pos, act, y)
        return (
            (w, act, y, x),
            s.view(x, prob, prior0),
            wt,
            wt,
            pos,
            np.ones_like(w.d),
            0,
            [],
        )
    front = np.where(prefix & early, loc, 3)
    first = ask(front)
    start = now()
    neg = s.a.h.channel(w._replace(d=-w.d), trained[0], "memory")
    record, counts = ledger(pos, neg, front, first, FRONT, check, arm == "external")
    hist = record.sum(0)
    np.testing.assert_array_equal(hist[:, 1:4], hist[:, 7:])
    pre = distribution(hist, "memory")
    before, m0 = channels(pos, neg, pre, arm, check)

    def choose(values):
        return s.i.m.b.pick(s.d.score(values, prob, prior0, trained[1][2].kernel))

    mid = np.full(N, 3, dtype=int)
    ids = np.flatnonzero(early & pilot)
    if arm == "roundrobin":
        mid[ids] = np.arange(len(ids)) % 3
    elif arm == "normal":
        mid[ids] = choose(before)[ids]
    elif len(ids):
        mid[ids] = s.i.m.b.pick(information(pos, neg, ids, pre))
    duration = now() - start
    second = ask(mid)
    start = now()
    update, asked = ledger(pos, neg, mid, second, BACK, check, arm == "external")
    state = hist + update.sum(0)
    post = distribution(state, "memory")
    after, m1 = channels(pos, neg, post, arm, check)
    best = choose(after)
    if arm in ("zero", "opposite", "persistent", "known", "shared"):
        before, m0 = channels(pos, neg, distribution(hist, arm), arm, False)
        after, m1 = channels(pos, neg, distribution(state, arm), arm, False)
    if arm == "stale":
        after, m1 = before, m0
    if arm == "guard":
        if pre[:, 1:7].sum() < 0.75:
            before, m0 = pos, 1.0
        if post[:, 1:7].sum() < 0.75:
            after, m1 = pos, 1.0
    if arm == "action":
        before = after = pos
        m0 = m1 = 1.0
    rows = tuple(
        np.where(prefix, a, np.where(pilot, b, z))
        for a, b, z in zip(pos, before, after, strict=True)
    )
    scale = np.where(prefix, 1.0, np.where(pilot, m0, m1))
    duration += now() - start
    if agent is None:
        tail = np.where(early & target, best, 3)
        third = ask(tail)
    else:
        tail, third = agent.request(
            ask, early & target, best, post, pos, neg, choose, target
        )
    act = np.minimum(np.minimum(front, mid), tail)
    y = first + second + third
    assert np.array_equal(
        (front < 3).astype(int) + (mid < 3) + (tail < 3), early.astype(int)
    )
    x = job.reveal()
    v = s.view(x, prob, prior0)
    wt = direction(rows, act, y)
    if agent is not None:
        wt = agent.initial(wt, act, y)
    initial = direction(pos, act, y) if arm == "output" else wt
    diag = []
    if inspect:
        tailstate, tc = ledger(pos, neg, tail, third, BACK, False)
        diag = findings(
            pre,
            post,
            distribution(state, "persistent"),
            distribution(state, "shared"),
            counts,
            asked,
            tailstate.sum(0),
        ) + [tc]
    return (w, act, y, x), v, initial, wt, rows, scale, duration, diag


def follow_mass(w, both, need, combined, y, scale, stored, channels, arm, check):
    # The late sensor is independent of the fault in the first instrument.
    def recompute():
        later = s.a.h.channel(w._replace(d=w.d * scale), both, "memory")
        total = tuple(
            np.where(need, x, z) for x, z in zip(later, channels, strict=True)
        )
        return direction(total, combined, y)

    if arm == "rebuild":
        return recompute()
    base = stored.copy()
    ids = np.flatnonzero(need)
    if len(ids):
        z = type(w.z)(*(field[..., ids] for field in w.z))
        subset = w._replace(z=z, d=w.d[ids] * scale[ids])
        base[:, ids] = m.weights(subset, both[:, :, ids], combined[ids], y[ids])
    if check:
        ref = recompute()
        np.testing.assert_allclose(base, ref, atol=2e-12, rtol=0)
        np.testing.assert_array_equal(base[:, ~need], stored[:, ~need])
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
    child=64,
    agent=None,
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
        job, seed, k, trained, st, early, arm, check, link is not None, child, agent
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
    if agent is not None:
        revised = agent.update(revised, w, both, need, combined, y, req)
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
            if agent is not None and j % 2:
                agent.read(vs, op, S, ix, lock, base, j)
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
                source_diag if agent is None else [*source_diag, agent.report()],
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


def trial(seed, k, n, model, arms=CONTROLS, run=episode, assign=shifted, child=64):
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
        same = z if arm in ("old", "normal", "roundrobin", "parallel") else new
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
    truth = assignment(seed, k, child)
    assert sum(map(sum, (new[12][2], new[12][3], new[12][5]))) == int(new[14].sum())
    return {
        "work": new[23][:4].tolist(),
        "regime": assign(seed, k),
        "paths": rows,
        "phases": phases,
        "switches": switches,
        "channel": [
            round(float(t) * 1e6) for t in (z.mean(), (z**2).mean(), z.mean(), z.std())
        ],
        "truth": truth,
        "diagnostic": {
            key: item[12]
            for key, item in trace.items()
            if key in ("memory", "normal", "roundrobin", "parallel")
        },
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


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
