"""Route paid signs through protection and reselect type inputs with an exact pair shortcut."""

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
    u,
    unpack,
)
from rtm_repair_memodaydory_fieldashswift import (
    train as common,
)
from rtm_repair_memodaydory_goldenbaytern import rank_values

SEEDS = range(237101001, 237101005)

CPU = range(237133001, 237133004)
SIZES = (256, 1024)
ARMS = ("memory", "direct", "expanded", "external", "mask", "exact", "learned")
CELLS = ("policy_mask", "policy_early", "policy_delay")
CONTROLS = ARMS + (
    "early",
    "delay",
    "fixed_mask",
    "fixed_early",
    "fixed_delay",
    "output",
    "reverse",
    "uniform",
    "negative",
    "initial_mask",
    *CELLS,
    "learned_direct",
    "half",
)
LEVELS = ("output", "half", "memory")


def select(arm, y, need):
    name = arm.removeprefix("fixed_")
    name = name.removeprefix("policy_").removeprefix("initial_")
    if name == "half":
        return y * 0.5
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
    strength = int(policy[-1][0]) if arm in ("learned", "learned_direct") else -1
    mode = LEVELS[strength] if strength >= 0 else arm
    use = select(mode, y, need)
    full = wt
    masked = wt if use is y else m.weights(w, both, combined, use)
    denied = False
    keep_before = before
    if arm in CELLS or arm == "initial_mask":
        cand, _, _, _ = fusion.fused(v, op, masked, S, refs, req, choices)
        alt = np.where(req, cand, pub)
        pool = req & (alt != pub)
        denied = bool(pool.reshape(-1, 2).any(1).sum() < len(ids))
        if not denied:
            keep_before = alt
            if arm in CELLS:
                before = alt
                active = pool
                wt = masked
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
    wt = masked
    records = []
    skipped = 0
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
                    "memory" if arm in ("output", "learned", "learned_direct") else arm,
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
        prelock = viewed.u < 0.5 - 1.0e-8
        if j % 2:
            prelock |= carry
        for ix in blocks:
            if not expanded and not arm.startswith("fixed_") and arm != "exact":
                both_locked = np.repeat(prelock[ix[::2]] & prelock[ix[1::2]], 2)
                if both_locked.any():
                    bypass = ix[both_locked]
                    skipped += len(bypass) // 2
                    out[bypass] = pub[bypass]
                    locked[bypass] = True
                    if check:
                        vv = fusion.subset(viewed, bypass)
                        _, lk = layer.constrained(vv, op, S, refs, wt[:, bypass], False)
                        if j % 2:
                            lk |= carry[bypass]
                        assert lk.all()
                        np.testing.assert_array_equal(
                            layer.conditional(
                                vv, layer.factors(vv, op, wt[:, bypass]), S, lk
                            ),
                            out[bypass],
                        )
                    ix = ix[~both_locked]
                    if not len(ix):
                        continue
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
            if mode in ("output", "half") and j % 2:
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
                else req & ((out == pub) | (keep_before == pub))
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
                denied,
                skipped,
                keep_before,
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
                skipped,
            ]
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
    assert baseline == rows["exact"]
    assert rows["learned"] == rows["learned_direct"]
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
        for j in range(2 if key in CELLS else 0, 7 if key in CELLS else 8):
            np.testing.assert_array_equal(data[j], base[j])
        if key.startswith("fixed_"):
            for j in (8, 9, 10):
                np.testing.assert_array_equal(data[j], base[j])
    for j in (8, 9, 10):
        np.testing.assert_array_equal(trace["output"][j], trace["mask"][j])
    level = int(model[-1][-1][0])
    assert rows["learned"] == rows[LEVELS[level]]
    comparisons = []
    for cell in CELLS:
        b = trace[cell]
        shared = (b[0] == base[0]) & (b[0] >= 0)
        np.testing.assert_array_equal(b[1][shared], base[1][shared])
        original = base[0] >= 0
        plan = b[0] >= 0
        changed = original & ~shared
        assert changed.sum() == (plan & ~shared).sum()
        if b[14]:
            np.testing.assert_array_equal(b[0], base[0])
        comparisons.append(
            [
                int(k)
                for k in (
                    b[14],
                    original.sum(),
                    shared.sum(),
                    changed.sum(),
                    (original & plan & ~shared).sum(),
                    (base[16] != b[16]).sum(),
                    (base[11] != b[11]).sum(),
                )
            ]
        )
    np.testing.assert_array_equal(trace["initial_mask"][16], trace["policy_mask"][16])
    assert base[15] <= int(base[5].sum()) * 2
    return {
        "paths": rows,
        "reschedule": comparisons,
        "skip": [int(base[15]), int(base[5].sum()) * 2],
        "selected": level,
        "learned": {key: contrast(obs["learned"], v) for key, v in obs.items()},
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


def choose_level(report):
    best = report[-1]
    allowed = [i for i, r in enumerate(report) if r[3] >= best[3] and r[4] >= best[4]]
    return max(
        allowed, key=lambda i: (report[i][0] + report[i][1] + 2 * report[i][2], i)
    )


def train(seed, develop=True):
    start = now()
    fit = common(seed)
    if not develop:
        return fit
    model = unpack(fit["params"])
    report = np.zeros((3, 5), int)
    for offset in (54, 59):
        for k in range(8):
            for j, key in enumerate(LEVELS):
                row = episode(seed + offset + 100 * k, k, 256, *model, key)[0]
                report[j] += np.array([*row[3], *[g[1] + g[2] - g[3] for g in row[6]]])
    selected = choose_level(report)
    fit["params"][-1].append([selected])
    fit.update(selection=report.tolist(), fit=now() - start, peak=peak())
    return fit


def batch(seed):
    fit = train(seed)
    model = unpack(fit["params"])
    data = [trial(seed + 100 * k, k, 256, model) for k in range(8)]
    return [data, fit["quality"], fit["selection"]]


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
            normal = child("train", seed, 0)
            learned = child("train", seed, 1)
            assert normal["params"][:-1] == learned["params"][:-1]
            assert normal["params"][-1] == learned["params"][-1][:-1]
            trained[seed] = (normal, learned)
        model = trained[seed][arm == "learned"]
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
                and info[-1] <= 4 * it[1][4]
                and sum(info[7:10]) <= parts[3]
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
                for key in ("direct", "expanded", "external", "exact"):
                    assert result["memory"] == result[key]
                for item in result.values():
                    assert item[1][:6] == result["memory"][1][:6]
                    assert item[1][11:] == result["memory"][1][11:]


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        out = study(SEEDS)
    elif args[0] == "train":
        out = train(int(args[1]), bool(int(args[2])))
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
