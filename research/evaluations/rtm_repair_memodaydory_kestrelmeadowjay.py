"""Separate past direction odds and response evidence under fixed interventions."""

import json
import subprocess
import sys
from copy import copy
from pathlib import Path
from time import perf_counter_ns as now
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_winterbrookfinch as generator
from rtm_repair_memodaydory_cloverbridgetern import expand as enumerate_signs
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

SEEDS = range(239101001, 239101005)
CPU = range(239133001, 239133004)
SIZES = (256, 1024)
ARMS = ("memory", "direct", "expanded", "external", "old", "local", "output")
CONTROLS = ARMS + (
    "mask",
    "reverse",
    "uniform",
    "negative",
    "zero",
    "opposite",
    "first",
    "rest",
)


def shifted(seed, k):
    rng = fresh(seed - 100 * k, 54)
    allocation = np.stack([rng.permutation(4) for _ in range(2)]) < 2
    return bool(allocation[k % 2, k // 2])


def environment(seed, k, n):
    calls = []

    def draw(rng, m, h, L=16, flip=False):
        assert L == 16 and not flip and m == 2 * n
        initial = rng.integers(2, size=m)
        probs = np.full((L, 1), h, dtype=float)
        if shifted(seed, k):
            probs[-1] = 1.0 - h
        moves = rng.random((L, m)) < probs
        calls.append(h)
        return np.bitwise_xor.accumulate(np.vstack([initial, moves]), axis=0)

    with patch.object(generator, "switched", draw):
        job = d.new_job(seed, k, n)
    assert len(calls) == 1 and calls[0] == job.h
    return job


def peers(w, coef, act, reply, early, check=False):
    # Condition on the chosen action. Do not include the current pair's responses.
    if not np.any(w.d):
        return np.zeros_like(w.d), 0.0
    idx = np.flatnonzero(early)
    signal = np.zeros_like(w.d)
    pos, neg = (
        m.weights(w._replace(d=w.d * sign), coef, act, reply).sum(0)
        for sign in (1.0, -1.0)
    )
    assert np.all(pos[idx] > 0) and np.all(neg[idx] > 0)
    signal[idx] = np.log(pos[idx]) - np.log(neg[idx])
    pair = signal.reshape(-1, 2).sum(1)
    left = np.r_[0.0, np.cumsum(pair[:-1])]
    right = np.r_[np.cumsum(pair[:0:-1])[::-1], 0.0]
    if check:
        np.testing.assert_allclose(
            left + right, pair.sum() - pair, atol=1.0e-10, rtol=0
        )
        for i in (0, len(pair) // 2, len(pair) - 1):
            assert abs(left[i] + right[i] - np.delete(pair, i).sum()) < 1.0e-10
    return np.repeat(np.tanh(0.5 * (left + right)), 2), float(pair.sum())


def rescale(weight, old, new, choose):
    out = weight.copy()
    prev = old[choose]
    assert ((prev > 0) & (prev < 1)).all()
    out[0, choose] *= new[choose] / prev
    out[1, choose] *= (1.0 - new[choose]) / (1.0 - prev)
    return out


def update(
    arm,
    w,
    both,
    combined,
    y,
    raw,
    prior,
    conflict,
    available,
    early,
    req,
    carry,
    scale,
    check=False,
):
    if arm in ("old", "uniform", "negative"):
        return raw
    if arm == "local":
        return rescale(raw, prior, np.full_like(prior, 0.55), conflict)
    if arm in ("mask", "reverse"):
        return m.weights(
            w, both, combined, np.where(available, 0.0 if arm == "mask" else -y, y)
        )
    if arm == "zero":
        scale = np.zeros_like(scale)
    if arm == "opposite":
        scale = -np.ones_like(scale)
    apply = req & (w.d != 0)
    if arm == "first":
        apply &= early
    if arm == "rest":
        apply &= ~early
    closed = np.repeat(carry.reshape(-1, 2).all(1), 2)
    use = apply & ~closed
    if not use.any():
        return raw
    ids = np.flatnonzero(use)
    z = type(w.z)(*(field[..., ids] for field in w.z))
    revised = w._replace(z=z, d=w.d[ids] * scale[ids])
    changed = m.weights(revised, both[:, :, ids], combined[ids], y[ids])
    if check:
        signs = np.minimum(combined, 2)
        a = enumerate_signs(w, signs, y, both)
        b = enumerate_signs(w._replace(d=-w.d), signs, y, both)
        mixture = (1.0 + scale) * 0.5
        np.testing.assert_allclose(
            changed, (mixture * a + (1.0 - mixture) * b)[:, ids], atol=2.0e-12, rtol=0
        )
    out = raw.copy()
    out[:, ids] = changed
    return out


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
    raw = wt
    prior_direction = 0.55 + 0.45 * st[3][0]
    post = full[0] / full.sum(0)
    available = early & req
    dispute = available & ((post - 0.5) * (prior_direction - 0.5) < 0)
    diagnostics = []
    targets = req & (w.d != 0)
    begin = now()
    scale, llr = (
        peers(w, coef, ctx[1], ctx[2], early, check)
        if arm
        in ("memory", "direct", "expanded", "external", "output", "first", "rest")
        else (np.ones_like(w.d), 0.0)
    )
    peer_time = now() - begin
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
                arm,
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
    for key, data in trace.items():
        for j in (*range(9), 10, 12, 13, 14, 15, 16, 17, 18):
            np.testing.assert_array_equal(data[j], base[j])
        assert rows[key][1][:8] == rows["old"][1][:8]
        if key not in ("uniform", "negative"):
            assert rows[key][2] == rows["old"][2]
    np.testing.assert_array_equal(trace["output"][9], base[9])
    available, surprise, against, conflict, small, zero = base[17]
    assert not (conflict & ~against).any()

    def count(*v):
        return [int(x.sum()) for x in v]

    stats = {}
    for arm, z in trace.items():
        mask = (
            available
            if arm in ("mask", "reverse")
            else (conflict if arm == "local" else base[18])
        )
        if arm == "first":
            mask = mask & base[14]
        if arm == "rest":
            mask = mask & ~base[14]
        changed = z[11] != base[11]
        freed = base[9] & ~z[9]
        added = z[9] & ~base[9]
        combined = np.repeat(mask.reshape(-1, 2).any(1), 2)
        if arm not in ("uniform", "negative", "old"):
            assert not ((changed | freed | added) & ~combined).any()
        assert not (changed & base[10]).any()
        stats[arm] = count(
            mask,
            mask & base[10],
            mask & base[9],
            freed,
            added,
            changed,
            changed & ~mask,
            changed & obs["old"][1],
            changed.reshape(-1, 2).any(1),
            combined[::2],
            combined[::2] & base[10][::2] & base[10][1::2],
        )
    events = count(
        available,
        surprise,
        against,
        conflict,
        conflict & surprise,
        conflict & small,
        conflict & zero,
        conflict & base[10],
        conflict & base[9],
        conflict.reshape(-1, 2).any(1),
        available & ~conflict,
        available & small,
        available & zero,
    )
    learned = trace["memory"]
    q0 = learned[19]
    swapped = shifted(seed, k)
    for arm in ("direct", "output", "expanded", "external", "first", "rest"):
        np.testing.assert_array_equal(q0, trace[arm][19])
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
        "detector": detector,
        "partition": partition,
        "paths": rows,
        "events": events,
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
                and len(info) == 11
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
