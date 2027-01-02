"""Measure training block sizes and pairwise dispatch under identical observations."""

import rtm_repair_memodaydory_coastlavendertern as policyfit
import rtm_repair_memodaydory_flintbankpipit as review
import rtm_repair_memodaydory_granitepondtern as shared
import rtm_repair_memodaydory_mapleislejay as inferred

PROFILES = []


def family(arm):
    return (
        "expanded"
        if arm.startswith("expanded")
        else "screened"
        if arm.startswith("screened")
        else "memory"
    )


def block(arm, S, n):
    return 256


import functools
import itertools
import json
import operator
import resource
import subprocess
import sys
from copy import copy
from pathlib import Path
from time import perf_counter_ns as now
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_ashenridgerail as dp
import rtm_repair_memodaydory_bluevallelark as probes
import rtm_repair_memodaydory_cedarfieldchat as gate
import rtm_repair_memodaydory_cedarisleauk as nowgate
import rtm_repair_memodaydory_coralbrooklark as recent
import rtm_repair_memodaydory_dawnwillowgull as probe_model
import rtm_repair_memodaydory_dewbrookwren as u
import rtm_repair_memodaydory_flintbeachwren as gates
import rtm_repair_memodaydory_greyforestchat as layer
import rtm_repair_memodaydory_heatherbrooklark as fast
import rtm_repair_memodaydory_olivebrooktern as group
import rtm_repair_memodaydory_palesprucetern as fusion
import rtm_repair_memodaydory_pineduskfinch as m
from rtm_repair_memodaydory_amberstreamfinch import prior as shared_prior
from rtm_repair_memodaydory_ashenridgerail import base as env
from rtm_repair_memodaydory_ashenridgerail import cal
from rtm_repair_memodaydory_ebonyheathtern import a, b, c
from rtm_repair_memodaydory_firbanklark import unpack as mask_from
from rtm_repair_memodaydory_heatherbrooklark import d as route
from rtm_repair_memodaydory_heatherbrooklark import g, h, s, t
from rtm_repair_memodaydory_mistfordfinch import q
from rtm_repair_memodaydory_tidewindheron import storage

SEEDS = range(225501001, 225501005)
CPU = range(225533001, 225533004)
ARMS = (
    "memory",
    "direct",
    "expanded",
    "screened",
    "eager",
)


def name(arm):
    return "four"


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


CLOCK = np.zeros(8, dtype=np.int64)


def chunked(seed, k, trained, est, n=256):
    dev = gate.d.job(seed + 5000, k, n)
    R, _ = gate.base.table(seed, k)
    S, _ = gate.d.graph(seed + 7000, k, 0.12)
    st = s.start(dev, trained)
    w, u, _p, _rows, q = st
    _, v, _ = s.finish(dev, trained, st, np.full(len(u), 3))
    safe = gate.f.certificate(u, R)
    active = t.active(u, dev.size)
    count = active.reshape(-1, 2).sum(1)
    group = gate.strata(st)
    instant = np.empty(len(u))
    baseline = np.empty(len(u))
    later = np.empty((2, 2, len(count)))
    x, y, z, b0, r0 = w.z
    for start in range(0, len(u), 64):
        ix = slice(start, start + 64)
        sub = w._replace(
            z=type(w.z)(x[:, ix], y[:, ix], z[ix], b0[ix], r0[ix]), d=w.d[ix]
        )
        part = route.e.subset(v, ix)
        paths = h.project(part, trained[1][2], S)
        size = len(part.u)
        r, p0, b = dp.probability(sub, trained[0], paths, np.zeros(size))
        baseline[ix] = r
        instant[ix] = np.where(active[ix], (p0 * b).sum(2)[np.arange(size), q[ix]], r)
        allowed = active[ix] & ~gate.f.certificate(u[ix], S)
        for j, fail in enumerate((0.0, 0.2)):
            stats = dp.probability(sub, est, paths, np.full(size, fail))
            for i, fee in enumerate((0.0015, 0.0075)):
                later[i, j, start // 2 : (start + size) // 2] = gate.late_value(
                    stats, allowed, fee
                )
        del paths
    # Initial probabilities are independent of the verification opportunity.
    gain = instant[::2] * instant[1::2] - baseline[::2] * baseline[1::2]
    table = np.zeros((2, 2, 4), bool)
    for j in (0, 1):
        for i, fee in enumerate((0.0015, 0.0075)):
            adv = 0.75 * (gain - later[i, j]) - fee * count
            for m0 in range(4):
                use = safe[::2] & (group == m0) & (count > 0)
                table[i, j, m0] = bool(use.any() and adv[use].mean() > 0)
    return table.tolist()


def fit_one(seed, k, trained):
    est = cal.select(cal.portfolio(seed, k), trained)["memory"]
    with patch.object(gate.base, "table", probe_model.w.c.isolated.first):
        theta = chunked(seed, k, trained, est)
    return est.tolist(), theta


def tune(seed, trained, kind):
    assert kind == "four"
    return [fit_one(seed + 100 * k, k, trained) for k in range(8)], probes.learn(seed)


def compiled(arm, trained, params):
    items, state = params
    assert arm in ARMS
    policy = probes.predict(state)
    return trained, [(np.asarray(est), theta, policy) for est, theta in items]


ROUTING = np.zeros(5, dtype=np.int64)
TRACE = np.zeros(4, dtype=np.int64)
REUSE = np.zeros(6, dtype=np.int64)


def collect(seed, k, arm, high):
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
    high.append(peak())
    begin = now()
    first = gates.history(old["R"], old["M"], past, prior)
    z, (ids0, _) = gates.decode(R, F, M, obs, first, style="four")
    size, width = len(ids0), 4
    ROUTING[0] += now() - begin
    ROUTING[1] += size
    ROUTING[2] += len(M) * size
    ROUTING[3] += len(M) * width
    ROUTING[4] += held.sum()
    return (
        log,
        (ids, bad.ravel()[ids], clean.ravel()[ids]),
        R,
        F,
        z,
        law,
        (*past, M, *obs),
    )


def views(R, F, z, history):
    idx, params = history
    L, H = u.p.branches(R, history)
    return u.p.route(L, H, z), (
        m.layer(R, params[2]),
        np.where(F[..., idx, None], H, L),
        R,
    )


def span(change, j):
    ids, wrong, right = change
    hi = (0, len(ids) // 3, 2 * len(ids) // 3, len(ids))
    sl = slice(hi[j - 1], hi[j])
    return ids[sl], wrong[sl], right[sl]


def edit(log, change, j, undo=False, epoch=0):
    if not j:
        return 0
    ids, wrong, right = span(change, j)
    before, after = (right, wrong) if undo else (wrong, right)
    log.revise(ids, np.full_like(ids, epoch), before, after)
    return len(ids)


def restrict(public, lock, labels, p):
    scores = np.where(lock[:, None] & (labels != public[:, None]), 0.0, p)
    return route.a.g.winner(labels, scores)


def dense(public, lock, raw):
    return restrict(
        public,
        lock,
        np.broadcast_to(np.arange(raw.shape[1]), raw.shape),
        raw / raw.sum(1, keepdims=True),
    )


SPARSE = np.zeros(5, dtype=np.int64)
BYPASS = np.zeros(3, dtype=np.int64)
SIZES = (16, 24, 48, 1024)


def useful(width, pairs):
    return pairs > 0 and (1.0 - 5.0 / width) ** (2 * pairs) >= 0.10


def selected_views(P, F, signs, fit, labels):
    cols = np.unique(labels)
    width = P.shape[1]
    SPARSE[:3] += [1, width, len(cols)]
    if len(cols) == width:
        return views(P, F, signs, fit), None
    rows = signs.reshape(2, width)[:, cols].ravel()
    sub = P[:, cols]
    packet = views(sub, F[:, cols], rows, fit)
    index = np.full(width, -1, dtype=np.int64)
    index[cols] = np.arange(len(cols))
    SPARSE[3:] += [index.nbytes, cols.nbytes + sub.nbytes + rows.nbytes]
    return packet, index


def projected(v, tool, wt, T, index):
    if index is None:
        return route.dot(v, tool, wt, T)
    p = np.zeros((2, len(v.u), T.shape[1]))
    labels = index[v.labels]
    assert labels.min() >= 0
    for j in (0, 1):
        np.put_along_axis(p[j], labels, tool[j] * wt[j][:, None], axis=1)
    out = (p @ T).sum(0) * v.u[:, None]
    out[np.arange(len(v.u)), g.public(v)] += (1 - v.u) * p.sum((0, 2))
    return out


def apply(arm, v, op, S, tables, wt, retain, index=None):
    pub = g.public(v)
    out = pub.copy()
    lock = retain.copy()
    cap = block(arm, S, len(pub))
    for i in range(0, len(pub), cap):
        ix = slice(i, i + cap)
        part = route.e.subset(v, ix)
        saved = lock[ix]
        sub = wt[:, ix]
        tool = h.a.f.channels(part._replace(u=np.ones_like(part.u)), op)

        def opened(ix=ix, saved=saved):
            return np.repeat(~saved.reshape(-1, 2).all(1), 2)

        def project(T, take, part=part, tool=tool, sub=sub):
            if take.all():
                return projected(part, tool, sub, T, index)
            return projected(
                route.e.subset(part, take), tool[:, take], sub[:, take], T, index
            )

        tt = now()
        for T in tables:
            take = opened()
            if not take.any():
                break
            if take.any():
                saved[take] |= g.vote(project(T, take)) == pub[ix][take]
        CLOCK[1] += now() - tt
        tt = now()
        take = opened()
        if take.any():
            out[ix][take] = dense(pub[ix][take], saved[take], project(S, take))
        CLOCK[2] += now() - tt
    return out, lock


def restricted(w, v, op, S, fail, allowed, est):
    mask = np.repeat(allowed.reshape(-1, 2).any(1), 2)
    n = len(mask)
    r = np.ones(n)
    p = np.zeros((n, 3, 3))
    p[:, :, 2] = 1
    vals = np.ones_like(p)
    if mask.any():
        x, y, u, z, q = w.z
        sub = w._replace(
            z=type(w.z)(x[:, mask], y[:, mask], u[mask], z[mask], q[mask]), d=w.d[mask]
        )
        paths = h.project(route.e.subset(v, mask), op, S)
        r[mask], p[mask], vals[mask] = dp.probability(sub, est, paths, fail[mask])
    return r, p, vals


def new_job(seed, k, n):
    return nowgate.job(seed, k, n, probes.switch)


METRICS = np.zeros(7, dtype=np.int64)


def initial(v, op, wt, S, tables):
    start = now()
    pub = g.public(v)
    rows = np.arange(len(pub))
    tool = h.a.f.channels(v._replace(u=np.ones_like(v.u)), op)

    def proj(T):
        raw = route.dot(v, tool, wt, T)
        return raw / raw.sum(1, keepdims=True)

    def margin(p, selected):
        prob = p[rows, selected].copy()
        p[rows, selected] = -np.inf
        return prob, prob - p.max(1)

    m = np.full(len(pub), np.inf)
    lock = np.zeros(len(pub), bool)
    for T in tables:
        raw = route.dot(v, tool, wt, T)
        lock |= g.vote(raw) == pub
        p = raw / raw.sum(1, keepdims=True)
        m = np.minimum(m, -margin(p, pub)[1])
    mid = now()
    p = proj(S)
    pred = restrict(pub, lock, np.broadcast_to(np.arange(p.shape[1]), p.shape), p)
    value, gap = margin(p, pred)
    state = (m, lock, pred, value, gap)
    end = now()
    CLOCK[1] += mid - start
    CLOCK[2] += end - mid
    return state


def capture(arm, v, op, wt, S, tables):
    oldtime = CLOCK[1] + CLOCK[2]
    start = now()
    base = (S, tables) if family(arm) == "screened" else (np.zeros(4), ())
    rows = []
    for i in range(0, len(v.u), 256):
        ix = slice(i, i + 256)
        rows.append(initial(route.e.subset(v, ix), op, wt[:, ix], S, tables))
    state = base + tuple(np.concatenate(col) for col in zip(*rows, strict=True))
    METRICS[4] += storage(state)
    elapsed = now() - start
    CLOCK[2] += elapsed - (CLOCK[1] + CLOCK[2] - oldtime)
    METRICS[5] += elapsed
    return state


def step(a, b):
    if a is b:
        return 0.0
    x = np.subtract(a, b)
    np.abs(x, out=x)
    return x.max()


def distance(first, last, width):
    if np.array_equal(first, last):
        return 0.0
    x = np.subtract(last, first)
    denom = max(1.0 + first.sum(), 1.0 + last.sum()) - 1.0e-12
    if denom <= 1.0e-9:
        return 1.0
    diff = max(x.clip(min=0.0).sum(), -x.clip(max=0.0).sum())
    floor = width * 1.0e-10 if not np.any(first) or not np.any(last) else 0.0
    return min(1.0, (diff + floor + 1.0e-12) / denom + 1.0e-12)


def allowance(initial, current, width):
    start, x = initial
    final, y = current
    bound = [distance(i, j, width) for i, j in zip(x, y, strict=True)]
    active = max(bound[:2])
    branch = (
        active
        if start == final
        else max(active, distance(x[0], y[1], width), distance(x[1], y[0], width))
    )
    return active, bound[2], branch, 0.0


def guaranteed(carry, m, lock, v, gap, dref, dactive):
    mate = np.arange(len(v)) ^ 1
    stable = np.where(
        lock, carry | (m < -2 * dref - 1.0e-9), ~carry & (m > 2 * dref + 1.0e-9)
    )
    lead = gap - 2 * dactive - 1.0e-9
    safe = lock | (lead * np.maximum(0.0, (v - dactive)[mate] - 1.0e-9) > 1.0e-10)
    return (stable & safe).reshape(-1, 2).all(1)


def certify(arm, state, v, S, tables, carry):
    P, old, m, lock, _ans, value, gap = state
    if family(arm) == "screened":
        delta = v.u * step(P, S)
        delta_ref = v.u * max(step(a, b) for a, b in zip(old, tables, strict=True))
    else:
        delta = v.u * P[0]
        delta_ref = v.u * P[1:].max()
    return guaranteed(carry, m, lock, value, gap, delta_ref, delta)


def reread(arm, state, v, op, S, tables, wt, carry, lazy=None):
    begin = now()
    stable = certify(arm, state, v, S, tables, carry)
    forced = carry.reshape(-1, 2).all(1)
    take = np.repeat(~(stable | forced), 2)
    METRICS[:4] += [
        len(forced),
        int(forced.sum()),
        int((stable & ~forced).sum()),
        int(take.sum() // 2),
    ]
    ans = state[4].copy()
    lock = state[3].copy()
    ids = np.repeat(forced, 2)
    ans[ids] = g.public(v)[ids]
    lock[ids] = True
    duration = now() - begin
    METRICS[6] += duration
    CLOCK[0] += duration
    if take.any():
        part = route.e.subset(v, take)
        index = None
        if lazy is not None:
            stamp = now()
            width = lazy[0].shape[1]
            if useful(width, len(part.labels) // 2):
                (subset, refs), index = selected_views(*lazy, part.labels)
            else:
                subset, refs = views(*lazy)
                BYPASS[:] += [1, 2 * width, len(part.labels) // 2]
            built = now() - stamp
            REUSE[5] += built
            CLOCK[0] += built
            if S is not None:
                cols = np.arange(width) if index is None else np.unique(part.labels)
                for a0, b0 in zip((subset, *refs), (S, *tables), strict=True):
                    np.testing.assert_allclose(a0, b0[:, cols], atol=2e-12, rtol=0.0)
            S, tables = subset, refs
        ans[take], lock[take] = apply(
            arm, part, op, S, tables, wt[:, take], carry[take], index
        )
    return ans, lock


def exercise(job, trained, arm, check=False, reads=4):
    assert reads in (1, 2, 4)
    stamp = [now()]
    high = [peak()]
    trained, params = trained
    coef, model = trained
    op = model[2]
    seed = job.seed
    k = seed % 1000 // 100
    est, theta, policy = params[k]
    est = np.asarray(est)
    fee, fail = m.prices(seed, job.n // 2)
    R, law = m.table(seed, k)
    st = s.start(job, trained)
    w, u, _p, _rows, loc = st
    safe = fast.certificate(u, R)
    action = gate.decide(st, safe, fee, fail, theta)
    probe = copy(job)
    stamp.append(now())
    ctx, v, r = s.finish(job, trained, st, np.where(action, loc, 3), False)
    early = ctx[1]
    one = fast.prepare(v, op, R, safe)
    first = fast.read(one, r, v, R)[0]
    stamp.append(now())
    req = dp.chance(seed, len(u) // 2)
    high.append(peak())
    probe_time = now()
    log, change, P, F, signs, law2, records = collect(seed, k, arm, high)
    high.append(peak())
    history = log.fit()
    S, tables = views(P, F, signs, history)
    previous = history
    REUSE[0] += 1
    CLOCK[3] += now() - probe_time
    CLOCK[4] += len(records[-1])
    allowed = req & t.active(u, job.size) & ~fast.certificate(u, S) & ~action
    stats = restricted(w, v, op, S, fail, allowed, est)
    late, obs, second = dp.ask(
        seed, probe, allowed, fee, fail, stats, "pair", cal.regime(seed)
    )
    need = late < 3
    assert not (need & (early < 3)).any()
    y = np.where(need, obs, ctx[2])
    act = np.minimum(early, late)
    ix = np.minimum(act, 2)
    coef2 = env.merge(coef, est, need)
    events = [
        int((early < 3).sum()),
        int(need.sum()),
        int((need & (obs == 0)).sum()),
        second,
        int(req.sum() // 2),
    ]

    weight = np.asarray(c.weights(s.a.h.channel(w, coef2, "memory"), ix, y))
    high.append(peak())
    stampgate = now()
    pub = g.public(v)
    choices = policy(ctx[3], model[0], v.u)
    before, ids, actions, _ = fusion.fused(
        v, op, weight, S, tables, req, choices, cap=block(arm, S, len(req))
    )
    reply = probes.audit(ctx[3], ids, actions)
    update = v.u.copy()
    no, yes = [np.stack([arm0[j] for arm0 in choices])[actions, ids] for j in (1, 2)]
    update[ids] = np.where(reply, yes, no)
    v = v._replace(u=update)
    CLOCK[5] += now() - stampgate
    CLOCK[6] += int((actions == 0).sum())
    CLOCK[7] += int((actions == 1).sum())
    events.extend([int((actions == 0).sum()), int((actions == 1).sum())])
    high.append(peak())
    live = route.e.subset(v, req)
    parent = np.zeros(len(live.u), bool)
    states = []
    error = 0.0
    saved = np.array([], dtype=np.uint8)
    stamp.append(now())
    bank = baseline = lazy = None
    deltas = []
    for j in range(reads):
        start = now()
        TRACE[0] += edit(log, change, j)
        fit = log.fit() if j else history
        TRACE[1] += 1
        TRACE[2] += int(fit[0] != history[0])
        if j:
            check0 = now()
            same = previous[0] == fit[0] and np.array_equal(previous[1], fit[1])
            REUSE[1] += 1
            REUSE[2] += int(not same)
            REUSE[3] += int(same)
            if check:
                prev = S
            previous = fit
            check1 = now()
            if not same:
                if family(arm) == "memory" and req.any():
                    btime = now()
                    bank[0][:] = allowance(history, fit, P.shape[-1])
                    METRICS[6] += now() - btime
                del S, tables
                lazy = (P, F, signs, fit) if arm in ("memory", "direct") else None
                S, tables = (
                    (None, ())
                    if lazy is not None and not check
                    else views(P, F, signs, fit)
                )
            if check:
                delta = abs(prev - S)
                deltas.append(
                    [
                        int(delta.size),
                        int((delta != 0).sum()),
                        int((delta > 1.0e-12).sum()),
                        int(delta.shape[0] * delta.shape[1]),
                        int((delta != 0).any(axis=2).sum()),
                        int((delta > 1.0e-12).any(axis=2).sum()),
                        int((prev.argmax(2) != S.argmax(2)).sum()),
                    ]
                )
                refS, refT = views(P, F, signs, fit)
                for oldT, newT in zip((S, *tables), (refS, *refT), strict=True):
                    np.testing.assert_array_equal(oldT, newT)
            REUSE[4] += check1 - check0
            REUSE[5] += now() - check1
        retain = mask_from(saved, len(parent)) if j else parent
        out = first.copy()
        locks = np.zeros(len(v.u), bool)
        CLOCK[0] += now() - start
        if req.any():
            if reads == 1 or family(arm) == "expanded":
                out[req], locks[req] = apply(
                    arm, live, op, S, tables, weight[:, req], retain
                )
            elif not j:
                bank = capture(arm, live, op, weight[:, req], S, tables)
                if check:
                    baseline = (S, tables, *bank[2:])
                out[req], locks[req] = bank[4], bank[3]
            else:
                out[req], locks[req] = reread(
                    arm, bank, live, op, S, tables, weight[:, req], retain, lazy
                )
                if check and family(arm) == "memory":
                    for previous_table, active_table, limit in zip(
                        (baseline[0], *baseline[1]), (S, *tables), bank[0], strict=True
                    ):
                        assert step(previous_table, active_table) <= limit + 1.0e-12
                    anchored = certify("screened", baseline, live, S, tables, retain)
                    assert not (
                        certify(arm, bank, live, S, tables, retain) & ~anchored
                    ).any()
        start = now()
        if not j:
            saved = np.packbits((out[req] == pub[req]) | (before[req] == pub[req]))
        CLOCK[0] += now() - start
        if check:
            exact = group.Compact.refit(log)
            assert exact[0] == fit[0]
            e = float(np.max(abs(np.asarray(exact[1]) - np.asarray(fit[1]))))
            error = max(error, e)
            assert error < 2.0e-12
            V, refs = views(P, F, signs, exact)
            if req.any():

                def direct(R):
                    return m.a.c.mix(h.project(live, op, R, True), weight[:, req])

                flag = np.any(
                    np.stack([g.vote(direct(T)) for T in refs]) == pub[req], axis=0
                )
                if j:
                    flag |= mask_from(saved, len(flag))
                expected = layer.legacy.guard(
                    direct(V), np.where(flag, pub[req], -1), pub[req]
                )[0]
                np.testing.assert_array_equal(out[req], expected)
                np.testing.assert_array_equal(locks[req], flag)
        states.append((out, locks, np.asarray(fit[1]), act, y, np.array([fit[0]])))
        stamp.append(now())
        high.append(peak())
    if check:

        def restored(index):
            fit = log.fit()
            ref = states[index]
            assert fit[0] == ref[5][0]
            np.testing.assert_array_equal(np.asarray(fit[1]), ref[2])
            if req.any():
                active, controls = views(P, F, signs, fit)
                keep = mask_from(saved, len(parent)) if index else parent
                pred, mask = apply(
                    arm, live, op, active, controls, weight[:, req], keep
                )
                np.testing.assert_array_equal(pred, ref[0][req])
                np.testing.assert_array_equal(mask, ref[1][req])

        for t0 in range(reads - 1, 0, -1):
            edit(log, change, t0, True, 1)
            restored(t0 - 1)
        for t0 in range(1, reads):
            edit(log, change, t0, False, 2)
            restored(t0)
    target = np.where(req, h.target(job, seed + 12000, law2), h.target(job, seed, law))
    moved = int(safe.sum())
    if check:
        keep = storage(
            (
                w.z,
                w.d,
                early,
                ctx[2],
                R,
                P,
                S,
                tables,
                req,
                act,
                y,
                coef2,
                records,
                F,
                signs,
                change,
                before,
                ids,
                actions,
                reply,
                update,
            )
        )
        held = sum(x.nbytes for x in vars(log).values() if isinstance(x, np.ndarray))
        held += saved.nbytes
        return (
            [(*z, target, ids, actions, reply, update) for z in states],
            error,
            [keep, held, moved],
            deltas,
        )
    hits = q.hits(states[0][0] == target)
    changed = (states[0][0] != states[-1][0]).reshape(-1, 2)
    stamp.append(now())
    PROFILES.append(high + [peak()])
    return [
        np.diff(stamp).tolist()[:-1] + [0] * (4 - reads) + [stamp[-1] - stamp[-2]],
        hits,
        int(changed.sum()),
        int(changed.any(1).sum()),
        int((act < 3).sum()),
        moved,
        events,
    ]


def trial(seed, k, coef, n=256):
    data = {}
    err = 0.0
    refs = {}
    for arm in ARMS:
        job = new_job(seed, k, n)
        states, v, size, changes = exercise(job, compiled(arm, *coef), arm, True)
        err = max(err, v)
        ref = refs.setdefault(name(arm), states)
        if states is not ref:
            for item, base in zip(states, ref):
                np.testing.assert_array_equal(item[0], base[0])
        if states is not ref:
            for nowstate, before in zip(states, ref):
                for pos in (0, 1, 3, 4, 5, 6, 7, 8, 9, 10):
                    np.testing.assert_array_equal(nowstate[pos], before[pos])
                err = max(err, float(abs(nowstate[2] - before[2]).max(initial=0.0)))
        assert err < 2e-12
        y = states[0][6]
        old, new = states[0][0], states[-1][0]
        right = old == y
        repaired = new == y
        group = []
        for label in (0, 1):
            mask = job._episode.task._type == label
            group.append(
                [
                    int((v & mask).sum())
                    for v in (mask, right, repaired & ~right, right & ~repaired)
                ]
            )
        assert sum(row[1] for row in group) == int(right.sum())
        assert sum(row[1] + row[2] - row[3] for row in group) == int(repaired.sum())
        data[arm] = [
            int((old != new).sum()),
            int((old != new).reshape(-1, 2).any(1).sum()),
            q.score(y, old, new),
            q.hits(right),
            group,
            a.counts(states[0][3]),
            size,
            changes,
        ]
        assert data[arm][-1] == data["memory"][-1]
    return [data, err]


def slim(self, rng, states, size=6, models=c.e.a.c.v.MODELS, window=32768):
    shape = states.shape
    n = states.size
    bits = states.reshape(-1)

    def blocks():
        for begin in range(0, n, window):
            yield slice(begin, min(n, begin + window))

    def mask(j=None):
        out = np.empty(n, bool)
        for piece in blocks():
            p = 0.5 if j is None else np.where(bits[piece], models[1][j], models[0][j])
            out[piece] = rng.random(piece.stop - piece.start) < p
        return out

    def uniform():
        out = np.empty(n, np.int8)
        for piece in blocks():
            out[piece] = rng.integers(1, size, size=piece.stop - piece.start)
        return out

    def draw():
        keep = mask()
        v = uniform()
        v[keep] = 1
        return v

    assert 2 <= size <= 127
    truth = draw()
    self._copy = mask(1).reshape(shape)
    noisy = mask(2)
    extra = uniform()
    linked = mask(0)
    other = draw()
    other[linked] = truth[linked]
    other[noisy] = extra[noisy]
    self._other = other.reshape(shape)
    self._truth = truth.reshape(shape)
    self.calls = 0
    self.source = 1


def fit_shared(seed, compact=True, marks=None):
    model = c.b.f.e
    base = model.evidence

    def evidence(m, mat, log):
        n = log.left.shape[1]
        out = np.empty_like(log.left, dtype=np.float64)
        for i in range(0, n, 512):
            sl = slice(i, i + 512)
            part = type(log)(*(v[:, sl] for v in log))
            out[:, sl] = base(m, mat, part)
        return out

    def boundary():
        if marks is not None:
            marks.append((now(), peak()))

    fit0 = c.e.train
    fit1 = c.b.c.fit

    def slim_init(obj, *args, **kwargs):
        length = {"fine": 2048, "wide": 131072}.get(compact, 32768)
        slim(obj, *args, **kwargs, window=length)

    def calibration(s):
        if compact:
            with patch.object(c.e.a.c.t.m.Archive, "__init__", slim_init):
                result = fit0(s)
        else:
            result = fit0(s)
        boundary()
        return result

    def session(s):
        result = fit1(s)
        boundary()
        return result

    with (
        patch.object(model, "evidence", evidence),
        patch.object(c.e, "train", calibration),
        patch.object(c.b.c, "fit", session),
    ):
        result = c.fit(seed + 50)
    boundary()
    return result


def compare_training(seed, trained):
    coef, (typ, base, op) = c.fit(seed + 50)
    other, (types, anchor, learned) = trained
    assert typ.rate == types.rate
    np.testing.assert_array_equal(coef, other)
    np.testing.assert_array_equal(typ.table, types.table)
    for a0, b0 in ((base, anchor), (op, learned)):
        np.testing.assert_array_equal(a0.kernel, b0.kernel)
        assert (a0.low, a0.high, a0.switch) == (b0.low, b0.high, b0.switch)


def batch(seed):
    coef = fit_shared(seed)
    compare_training(seed, coef)
    params = tune(seed, coef, "four")
    with patch.object(gate.base, "table", probe_model.w.c.isolated.first):
        for k, (est, theta) in enumerate(params[0]):
            assert gate.train(seed + 100 * k, k, coef, np.asarray(est)) == theta
    return [
        trial(seed + 100 * k, k, (coef, params), SIZES[(seed - 1 + k) % 4])
        for k in range(8)
    ]


def study(seeds):
    return [batch(s) for s in seeds]


def pack(x):
    return [x.low, x.high, x.kernel.tolist(), x.switch]


def unpack(x):
    return b.e.Fit(x[0], x[1], np.asarray(x[2]), x[3])


def fit_cost(seed, kind):
    before = peak()
    start = now()
    marks = [(start, before)]
    coef, (typ, base, op) = fit_shared(
        seed, False if kind == "original" else kind, marks
    )
    params = [
        coef.tolist(),
        typ.rate,
        typ.table.tolist(),
        pack(base),
        pack(op),
        tune(seed, (coef, (typ, base, op)), "four"),
    ]
    return {
        "before": before,
        "stages": [[t - start, p] for t, p in marks],
        "fit": now() - start,
        "peak": peak(),
        "parameters": params,
    }


def worker(seed, n, arm, reads):
    before = peak()
    start = now()
    coeff, rate, table, base, op, params = json.load(sys.stdin)
    times = []

    def prepare(k):
        begin = now()
        job = new_job(seed + 100 * k, k, n)
        times.append(now() - begin)
        return job

    jobs = [prepare(k) for k in range(8)] if arm.endswith("batch") else []
    loaded = now()
    coef = (
        np.asarray(coeff),
        (b.c.Model(rate, np.asarray(table)), unpack(base), unpack(op)),
    )
    coef = compiled(arm, coef, params)
    prepared = now()
    warm = peak()
    rows = []
    for k in range(8):
        job = jobs[k] if jobs else prepare(k)
        rows.append(exercise(job, coef, arm, reads=reads))
        del job
    events = [row.pop() for row in rows]
    end = now()
    return {
        "reuse": REUSE.tolist(),
        "anchor": METRICS.tolist(),
        "sparse": SPARSE.tolist(),
        "bypass": BYPASS.tolist(),
        "routing": ROUTING.tolist(),
        "profiles": PROFILES,
        "setup": times,
        "events": events,
        "certificates": TRACE.tolist(),
        "kernels": CLOCK.tolist(),
        "seed": seed,
        "n": n,
        "arm": arm,
        "reads": reads,
        "before": before,
        "warm": warm,
        "peak": peak(),
        "prepare": loaded - start,
        "compile": prepared - loaded,
        "serve": end - prepared,
        "total": end - start,
        "rows": rows,
    }


def child(*args, data=None):
    return json.loads(
        subprocess.check_output(
            [sys.executable, __file__, *map(str, args)], input=json.dumps(data).encode()
        )
    )


def schedule():
    for j, seed in enumerate(CPU):
        for n in SIZES:
            for i in range(len(ARMS)):
                yield seed, n, ARMS[(i + j * 2 + SIZES.index(n)) % len(ARMS)], 4


MODES = ("influence", "refit", "rank", "opposite")


def trace_review(s, k):
    book = review.Archive(s, k)
    R, _, M, _, ask, _ = book.device(s, k, True)
    events = u.collect(s, R, ask, 768, 6)
    x, _r, y = events
    R1, F1, M1, _, ask1, _ = inferred.device(s, k)
    obs, _, _ = shared.observations(s, R1, ask1)
    out = {}
    eq = {}
    for j in range(4):
        key = MODES[(s + k + j) % 4]
        book.reads = {}
        t0 = now()
        seq = review.order(s, book.suspect)
        t1 = now()
        idx, clean, _, _, times, log = review.sequence_review(
            book,
            R,
            M,
            events,
            seq,
            "influence" if key == "refit" else key,
            (R1, F1, M1, obs),
            full=key == "refit",
        )
        times[0] += t1 - t0
        stamp = now()
        remaining = np.setdiff1d(seq, idx)
        _, _, num, den = review.trust(x, y, idx, remaining, clean)
        adjusted = review.revised(log, remaining, num, den, key == "refit")
        review.winner(adjusted)
        times[2] += now() - stamp
        total = now() - t0
        diff = len(idx[clean != y[idx]])
        assert total >= sum(times) and sum(book.reads.values()) == 64
        out[key] = [*times, total, 64, int(clean.nbytes), diff]
        eq[key] = (idx, adjusted)
    for lhs, rhs in zip(eq["influence"], eq["refit"], strict=True):
        np.testing.assert_array_equal(lhs, rhs)
    return out


def trace_fit(seed):
    start = now()
    weights, _ = policyfit.train(seed)
    elapsed = now() - start
    rows = []
    for k in range(8):
        s = seed + 100 * k
        old = shared_prior(s, k)["old"]
        R, F, M, _, ask, _ = inferred.device(s, k)
        obs, _, _ = shared.observations(s, R, ask)
        tim = []
        for par, count in zip(weights[:2], (384, 384), strict=True):
            t0 = now()
            f, a, _, _, X = policyfit.design(
                R, F, M, tuple(y[:count] for y in obs), old
            )
            t1 = now()
            choose = np.round(X @ par, 10) > 0
            result = np.where(choose, a, f)
            t2 = now()
            assert np.isfinite(result).all()
            tim.extend([t1 - t0, t2 - t1, len(f), int(choose.sum())])
        rows.append(tim)
    return [elapsed, rows]


def trace_pairs(seed):
    trained = c.fit(seed + 50)
    r = policyfit.core.sensor.learn(seed)
    par = policyfit.train(seed, trained, r)
    rows = []
    for k in range(8):

        def profile(args, k=k):
            select = args[-2]
            timings = [[], []]
            for j in range(6):
                for i in (0, 1) if (k + j) % 2 else (1, 0):
                    start = now()
                    item = policyfit.dispatch(*args, expanded=bool(i))
                    timings[i].append(now() - start)
                    del item
            rows.append([len(select), int(select.sum()), *timings])

        policyfit.trial(seed + 100 * k, k, trained, r, par, profile=profile)
    return rows


def measure():
    output = []
    models = {}
    for seed, n, arm, reads in schedule():
        key = seed, name(arm)
        if key not in models:
            variants = {}
            order = ["original", "fine", "four", "wide"]
            j = (seed - CPU.start) % 4
            for mode in order[j:] + order[:j]:
                variants[mode] = child("train", seed, mode)
            assert variants["original"]["parameters"] == variants["four"]["parameters"]
            models[key] = variants["four"]
            for mode in ("original", "fine", "wide"):
                assert variants[mode]["parameters"] == variants["four"]["parameters"]
                models[key][mode] = {
                    k: v for k, v in variants[mode].items() if k != "parameters"
                }
        train_record = models[key]
        item = child("worker", seed, n, arm, reads, data=train_record["parameters"])
        item.update(
            training={k: v for k, v in train_record.items() if k != "parameters"}
        )
        output.append(item)
    for seed in CPU:
        item = next(t for t in output if t["seed"] == seed)
        item["review"] = [trace_review(seed + 100 * k, k) for k in range(8)]
        item["selector"] = trace_fit(seed)
        item["projection"] = trace_pairs(seed)
    verify(output)
    return output


def verify(rows):
    assert [
        (record["seed"], record["n"], record["arm"], record["reads"]) for record in rows
    ] == list(schedule())
    for seed in CPU:
        tm, log = next(
            t["selector"] for t in rows if t["seed"] == seed and "selector" in t
        )
        assert (
            tm > 0
            and len(log) == 8
            and all(
                0 < v[j] and 0 < v[j + 1] and v[j + 2] >= v[j + 3] >= 0
                for v in log
                for j in (0, 4)
            )
        )
        projection = next(
            t["projection"] for t in rows if t["seed"] == seed and "projection" in t
        )
        assert len(projection) == 8
        for count, swaps, lhs, rhs in projection:
            assert (
                0 <= swaps <= count == 512
                and len(lhs) == len(rhs) == 6
                and min(lhs + rhs) > 0
            )
        group = [
            item["review"] for item in rows if item["seed"] == seed and "review" in item
        ]
        assert len(group) == 1 and len(group[0]) == 8
        for result in group[0]:
            assert set(result) == set(MODES)
            assert result["influence"][4:] == result["refit"][4:]
            for line in result.values():
                assert len(line) == 7 and sum(line[:3]) <= line[3] and min(line[:3]) > 0
                assert line[4] == 64 and line[5] >= line[4] and 0 <= line[6] <= line[4]
    for record in rows:
        assert len(record["setup"]) == 8 and min(record["setup"]) > 0
        assert (
            sum(record["setup"]) + sum(sum(q[0]) for q in record["rows"])
            <= record["total"]
        )
        for step in [
            record["training"],
            *[record["training"][z] for z in ("original", "fine", "wide")],
        ]:
            phases = step["stages"] + [[step["fit"], step["peak"]]]
            assert len(phases) == 5 and phases[0] == [0, step["before"]]
            assert all(
                t[0] < v[0] and t[1] <= v[1] for t, v in itertools.pairwise(phases)
            )
        n, h0, skip, redo, mem, stamp, spent = record["anchor"]
        if record["reads"] == 1 or family(record["arm"]) == "expanded":
            assert not any(record["anchor"])
        else:
            assert n == h0 + skip + redo == 3 * sum(e[4] for e in record["events"])
            assert (
                mem > 0
                and 0 < spent <= record["kernels"][0]
                and 0 < stamp <= sum(record["kernels"][1:3])
            )
        prof = record["profiles"]
        assert len(prof) == 8 and all(len(q) == 7 + record["reads"] for q in prof)
        marks = (
            [record["warm"]]
            + functools.reduce(operator.iadd, prof, [])
            + [record["peak"]]
        )
        assert marks == sorted(marks)
        cost, depth, live, full, held = record["routing"]
        assert (
            0 < cost <= record["kernels"][3]
            and depth == 32
            and 0 <= live <= full
            and held == sum((2 * n) // 4 for n in (18, 30, 50, 70)) * 2
        )
        calls, full, chosen, idx, nbytes = record["sparse"]
        assert 0 <= chosen <= full and nbytes >= idx >= 0 and calls <= 24
        if record["reads"] == 1 or family(record["arm"]) != "memory":
            assert (calls, full, chosen, idx, nbytes) == (0,) * 5
        assert calls + record["bypass"][0] <= 24
        if record["arm"] not in ("memory", "direct"):
            assert not any(record["sparse"] + record["bypass"])
        if record["arm"].startswith("direct"):
            twin = "memorybatch" if record["arm"].endswith("batch") else "memory"
            assert record["sparse"] == next(
                r["sparse"]
                for r in rows
                if r["arm"] == twin
                and r["reads"] == record["reads"]
                and r["seed"] == record["seed"]
                and r["n"] == record["n"]
            )
        n0, nv, redone, reused, reading, building = record["reuse"]
        assert n0 == 8 and nv == 8 * (record["reads"] - 1) and redone + reused == nv
        assert 0 <= reading + building <= record["kernels"][0]
        changed, solves, switches, reuses = record["certificates"]
        assert 0 <= switches <= solves and reuses == 0
        assert solves + reuses == 8 * record["reads"] and (changed > 0) == (
            record["reads"] > 1
        )
        assert record["kernels"][4] == 384 * 8
        assert (
            len(record["kernels"]) == 8
            and min(record["kernels"]) >= 0
            and sum(record["kernels"][:4]) + record["kernels"][5] <= record["serve"]
        )
        assert (
            record["peak"] >= record["warm"] >= record["before"] > 0
            and len(record["rows"]) == 8
        )
        assert (
            record["total"] == record["prepare"] + record["compile"] + record["serve"]
        )
        assert record["serve"] >= sum(sum(z[0]) for z in record["rows"])
        assert (
            record["training"]["fit"] > 0
            and record["training"]["peak"] >= record["training"]["before"]
        )
        for parts, (hit_x, hit_y, both), count, k, asks, bypass in record["rows"]:
            assert (
                len(parts) == 8
                and parts[3 + record["reads"] : 7] == [0] * (4 - record["reads"])
                and min(parts) >= 0
                and 0 <= both <= min(hit_x, hit_y) <= record["n"]
            )
            assert (
                max(hit_x, hit_y) <= record["n"] and hit_x + hit_y - both <= record["n"]
            )
            assert (
                0 <= asks <= 2 * record["n"]
                and 0 <= bypass <= 2 * record["n"]
                and bypass % 2 == 0
            )
            assert 0 <= count <= 2 * record["n"] and 0 <= k <= record["n"]
        for event, row in zip(record["events"], record["rows"], strict=True):
            x, y, z, b, h, flips, replicas = event
            assert flips + replicas <= h
            assert x + y == row[4] and max(b, z) <= y <= h * 2 <= record["n"] * 2
        assert record["kernels"][6:] == [
            sum(e[i] for e in record["events"]) for i in (5, 6)
        ]
        if record["arm"] in ARMS[1:]:
            ref = next(
                t
                for t in rows
                if t["seed"] == record["seed"]
                and t["n"] == record["n"]
                and t["arm"] == family(record["arm"])
                and t["reads"] == record["reads"]
            )
            assert record["routing"][1:] == ref["routing"][1:]
            if family(record["arm"]) != "expanded":
                assert ref["anchor"][:5] == record["anchor"][:5]
            if family(record["arm"]) in ("expanded", "screened"):
                other = next(
                    t
                    for t in rows
                    if (t["seed"], t["n"], t["reads"], t["arm"])
                    == (record["seed"], record["n"], record["reads"], "memory")
                )
                if family(record["arm"]) == "screened" and record["reads"] > 1:
                    assert other["anchor"][2] <= skip and other["anchor"][4] < mem
                assert record["events"] == other["events"] and [
                    s[1:] for s in record["rows"]
                ] == [s[1:] for s in other["rows"]]
            assert record["events"] == ref["events"]
            assert record["kernels"][4] == ref["kernels"][4]
            if record["arm"] == "direct":
                assert record["certificates"] == ref["certificates"]
            length = 6 if record["arm"] == "direct" else 5
            assert [z[1:length] for z in ref["rows"]] == [
                z[1:length] for z in record["rows"]
            ]


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        out = study(SEEDS)
    elif args[0] == "train":
        out = fit_cost(int(args[1]), args[2])
    elif args[0] == "worker":
        out = worker(int(args[1]), int(args[2]), args[3], int(args[4]))
    elif args == ["measure"]:
        out = measure()
    elif args[0] == "verify":
        verify(json.loads(Path(args[1]).read_text()))
        out = "verified"
    else:
        raise ValueError("unknown mode")
    print(json.dumps(out, sort_keys=True, allow_nan=False))
