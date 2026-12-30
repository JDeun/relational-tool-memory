"""Choose pre-observation response strength on separate development devices."""

import json
import subprocess
import sys
from copy import copy
from itertools import product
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
    train as common_train,
)

SEEDS = range(235101001, 235101005)
DOSES = {"mask": 0, "quarter": 1, "half": 2, "three": 3, "full": 4}
CPU = range(235133001, 235133004)
SIZES = (256, 1024)
ARMS = ("memory", "direct", "expanded", "external", "mask", "half", "full")
CONTROLS = ARMS + ("quarter", "three", "output", "uniform", "negative", "reverse")


def group_id(prior, kind):
    assert ((kind == 0) | (kind == 1)).all()
    return kind * 2 + (prior >= 0.90).astype(int)


def weight(arm, policy, prior, kind):
    if arm in DOSES:
        return np.full(len(kind), DOSES[arm], dtype=int)
    rule = np.asarray(policy[1], int)
    if arm == "reverse":
        rule = 4 - rule
    return rule[group_id(prior, kind)]


def make_examples(ids, kind, v, op, wt, frames, before, complete):
    paired = ids // 2
    q = (2 * paired[:, None] + np.array([0, 1])).ravel()
    group = group_id(v.u[ids], kind)
    if not len(ids):
        return [paired, group, np.empty((0, 5, 2), int)]
    hits = []
    parent = fusion.subset(v, q)
    pub = g.public(parent)
    x = wt[:, q]
    (old, refs), (new, last) = frames
    for level in range(5):
        score = parent.u.copy()
        score[2 * np.arange(len(ids)) + ids % 2] = mix(v.u[ids], complete, level)
        vs = parent._replace(u=score)
        initial, _ = layer.constrained(vs, op, old, refs, x, False)
        carry = (initial == pub) | (before[q] == pub)
        _, locked = layer.constrained(vs, op, new, last, x, False)
        output = layer.conditional(vs, layer.factors(vs, op, x), new, locked | carry)
        hits.append(output.reshape(-1, 2))
    return [paired, group, np.stack(hits, 1)]


def counts(record):
    paired, group, answers, target, types = record
    success = answers == target.reshape(-1, 2)[paired, None, :]
    tool = types.reshape(-1, 2)[paired, None, :].astype(bool)
    detail = np.stack(
        [
            success[:, :, 0],
            success[:, :, 1],
            success.all(2),
            (success & ~tool).sum(2),
            (success & tool).sum(2),
        ],
        axis=-1,
    )
    t = np.zeros((4, 5, 5), int)
    np.add.at(t, group, detail - detail[:, :1])
    return t


def optimize(stats):
    codes = np.array(list(product(range(5), repeat=4)), int)
    delta = stats[np.arange(4), codes].sum(1)
    full = stats[:, 4].sum(0)
    ok = (delta[:, 3] >= 0) & (2 * delta[:, 4] >= min(0, int(full[4])))
    score = delta[:, :3] @ [1, 1, 2]
    best = max(
        np.flatnonzero(ok), key=lambda i: (score[i], delta[i, 4], -codes[i].sum())
    )
    assert score[best] >= 0
    return codes[best].tolist(), delta[best].tolist(), full.tolist(), int(ok.sum())


def train(seed, adaptive=True):
    start = now()
    base = common_train(seed)
    if not adaptive:
        return base
    model = unpack(base["params"])
    stats = np.zeros((4, 5, 5), int)
    for offset in (54, 59):
        for k in range(8):
            record = []
            episode(seed + offset + 100 * k, k, 256, *model, "mask", development=record)
            stats += counts(record)
    rule, best, full, valid = optimize(stats)
    base["params"][-1].append(rule)
    base.update(
        selection=[rule, best, full, valid, stats.tolist()],
        common=base["fit"],
        fit=now() - start,
        peak=peak(),
    )
    return base


def mix(a, b, index):
    value = ((4 - index) * a + index * b) * 0.25
    assert ((value >= 0) & (value <= 1.0)).all()
    return value


def last_only(v, z, S, lock, w):
    # Only final masses change. Keep the old view and all locks.
    pub = g.public(v)
    row = np.arange(len(pub))
    keep = np.ones(len(pub), bool)
    scores = layer.expand(v, z, S, keep)
    pure = v._replace(u=np.ones_like(v.u))
    assert np.all(v.u > 0)
    mass = layer.expand(pure, z / v.u[None, :, None], S, keep)
    mass[row, pub] -= 1.0
    scores += (w - v.u)[:, None] * mass
    keep_value = scores[row, pub]
    scores[lock] = 0.0
    scores[lock, pub[lock]] = keep_value[lock]
    high = scores.max(1)
    cut = high[::2] * high[1::2] - 1.0e-12
    assert (cut > 0).all()
    a = (scores[::2] * high[1::2, None] >= cut[:, None]).argmax(1)
    b = (scores[1::2] * scores[row[::2], a, None] >= cut[:, None]).argmax(1)
    return np.column_stack((a, b)).ravel()


def inspect(v, op, wt, S, refs, ids, answers, locked, prior_lock):
    # Each selected pair contributes exactly one queried coordinate.
    if not len(ids):
        return np.zeros((0, 8))
    vs = fusion.subset(v, ids)
    z = layer.factors(vs, op, wt[:, ids])
    pub = g.public(vs)
    row = np.arange(len(ids))
    pure = vs._replace(u=np.ones_like(vs.u))
    matrix = fusion.aggregate(pure, op, wt[:, ids], S.shape[1])
    assert (vs.u > 0).all()

    def margin(T):
        p = matrix[0] @ T[0] + matrix[1] @ T[1]
        check = layer.expand(vs, z, T, np.ones(len(ids), bool))
        check[row, pub] -= 1.0 - vs.u
        np.testing.assert_allclose(check, p * vs.u[:, None], atol=2.0e-12, rtol=0)
        base = p[row, pub].copy()
        p[row, pub] = -np.inf
        check[row, pub] = -np.inf
        best = p.argmax(1)
        top = p[row, best]
        p[row, best] = -np.inf
        gap = (top - p.max(1)) * vs.u
        assert ((best == check.argmax(1)) | (gap <= 2e-12)).all()
        return vs.u * (1.0 + top - base) - 1.0, best, gap

    lead, top, gap = margin(S)
    refs = np.stack([margin(r)[0] for r in refs], 1)
    bound = refs.min(1)
    expected = (bound < 0) | prior_lock[ids]
    assert ((expected == locked[ids]) | (abs(bound) < 1.0e-9)).all()
    winner = np.where(locked[ids] | (lead <= 0), pub, top)
    unusual = winner != answers[ids]
    return np.column_stack([vs.u, lead, refs, top, gap, unusual])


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
    development=None,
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
    index = weight(arm, policy, v.u[ids], kind)
    selection = now() - timing
    observed = now()
    reply = probes.audit(ctx[3], ids, kind)
    response_time = now() - observed
    if arm in ("uniform", "negative"):
        renewed = revise(seed, arm, policy, F, bundle, next_first, old, take0)
    no, yes = [np.stack([p[j] for p in choices])[kind, ids] for j in (1, 2)]
    change_u = v.u.copy()
    complete = np.where(reply, yes, no)
    proposed = mix(v.u[ids], complete, index)
    if arm != "output":
        change_u[ids] = proposed
    desired = change_u.copy()
    desired[ids] = proposed
    records = []
    frames = []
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
                base = last_only(vs, z, S, lock, desired[ix])
                if check:
                    adjusted = vs._replace(u=desired[ix])
                    np.testing.assert_array_equal(
                        base,
                        layer.conditional(
                            adjusted, layer.factors(adjusted, op, wt[:, ix]), S, lock
                        ),
                    )
            out[ix] = base
            locked[ix] = lock
        if j < 2 and link is not None and arm in (*DOSES, "memory"):
            records.append(inspect(viewed, op, wt, S, refs, ids, out, locked, carry))
        if j < 2 and development is not None:
            frames.append((S, refs))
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
        callsigns = np.full_like(actions, -1)
        callsigns[ids] = reply.astype(int)
        link.extend(
            [
                actions,
                callsigns,
                original,
                before,
                history[1][0],
                history[1][1],
                pub,
                req,
                history[0][0],
                history[0][1],
                records,
                index,
                ids,
                v.u,
                complete,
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
            change_u,
            carry,
            *[item[i] for item in history for i in (0, 1, 2, 4)],
        ]
    )
    if development is not None:
        assert arm == "mask"
        samples = make_examples(ids, kind, v, op, wt, frames, before, complete)
        np.testing.assert_array_equal(
            samples[2][:, 0, :], history[1][0].reshape(-1, 2)[samples[0]]
        )
        development.extend(samples)
    target = np.where(req, h.target(job, seed + 12000, law2), h.target(job, seed, law))
    if development is not None:
        development.extend([target, job._episode.task._type])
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


def summarize(rec, empty, obs, zero):
    (
        a,
        _reply,
        _orig,
        before,
        out,
        lock,
        pub,
        _req,
        initial,
        firstlock,
        panels,
        index,
        ids,
        prior,
        complete,
    ) = rec
    base = empty[4]
    changed = out != base
    selected = a >= 0
    companion = np.repeat(selected.reshape(-1, 2).any(1), 2)
    assert not changed[~companion].any()
    last = out[ids] == pub[ids]
    prev = base[ids] == pub[ids]
    was = initial[ids] == pub[ids]
    second = lock[ids] & ~was
    assert not (before[ids] == pub[ids]).any()
    assert (last[was | second]).all()
    start, end = panels
    for panel, reference in zip(panels, empty[10], strict=True):
        np.testing.assert_array_equal(panel[:, 5], reference[:, 5])
    # Earliest decisive stage, then overlapping independent margin events.
    reason = np.select([firstlock[ids], was, second, last], [0, 1, 2, 3], default=4)
    flags = np.stack(
        [
            start[:, 2:5].min(1) < 0,
            start[:, 1] < 0,
            end[:, 2:5].min(1) < 0,
            end[:, 1] < 0,
        ],
        1,
    )
    masks = flags.astype(int) @ np.array([1, 2, 4, 8])
    final, group, reserved = obs
    right = zero[0]
    loss = group[ids] & right[ids] & ~final[ids]
    won = group[ids] & ~right[ids] & final[ids]
    keys = [
        ~prev & last,
        prev & ~last,
        ~last & ~prev & (out[ids] != base[ids]),
        loss,
        won,
        loss & reserved[ids],
    ]
    events = [int(v.sum()) for v in keys]
    events += [
        int(np.sum(changed & ~selected)),
        int(np.sum((right != final) & group & ~selected)),
        int(np.sum(start[:, 7])),
        int(np.sum(end[:, 7])),
    ]
    state = [
        int(z.sum())
        for z in [
            selected,
            firstlock[ids],
            was,
            second,
            last,
            (start[:, 6] <= 2.0e-12),
            (end[:, 6] <= 2.0e-12),
        ]
    ]
    stage = np.bincount(reason[loss], minlength=5)
    overlap = np.bincount(masks[loss], minlength=16)
    assert stage.sum() == overlap.sum() == loss.sum()
    return [
        state,
        events,
        stage.tolist(),
        overlap.tolist(),
        np.bincount(index, minlength=5).tolist(),
        [
            round(float(t), 10)
            for t in (
                prior[ids].sum(),
                complete.sum(),
                start[:, 0].sum(),
                start[:, 1].sum(),
                start[:, 2:5].min(1).sum(),
                end[:, 1].sum(),
                end[:, 2:5].min(1).sum(),
            )
        ],
    ]


def options(obs):
    # Per pair, preserve the correlation of all metrics under each single weight.
    def outcome(arm):
        good, tool, _ = obs[arm]
        pairs = good.reshape(-1, 2).astype(int)
        return np.column_stack(
            [
                pairs,
                pairs.prod(1),
                (good & ~tool).reshape(-1, 2).sum(1),
                (good & tool).reshape(-1, 2).sum(1),
            ]
        )

    base = outcome("mask")
    delta = np.stack([outcome(arm) - base for arm in DOSES], 1)
    keep = delta[np.any(delta != 0, axis=(1, 2))]
    return keep.tolist()


def audit(rows):
    baseline = rows["memory"]
    for arm in ("direct", "expanded", "external"):
        assert baseline == rows[arm], arm
    for it in rows.values():
        assert it[1][:9] == baseline[1][:9] and it[1][11:] == baseline[1][11:]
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
    for key, data in trace.items():
        for j in (0, 1, 2, 3, 6, 7, 12, 13, 14):
            np.testing.assert_array_equal(data[j], trace["memory"][j])
    for j in (5, 8, 9):
        np.testing.assert_array_equal(trace["mask"][j], trace["output"][j])
    for j in (11,):
        np.testing.assert_array_equal(trace["memory"][j], trace["output"][j])
    chosen = trace["memory"]
    touched = chosen[12] // 2
    for key in (4, 5, 8, 9):
        reconstructed = trace["mask"][key].reshape(-1, 2).copy()
        for index, dose in enumerate(DOSES):
            pairs = touched[chosen[11] == index]
            reconstructed[pairs] = trace[dose][key].reshape(-1, 2)[pairs]
        np.testing.assert_array_equal(chosen[key], reconstructed.ravel())
    reports = {
        arm: summarize(trace[arm], trace["mask"], obs[arm], obs["mask"])
        for arm in (*DOSES, "memory")
    }
    return {
        "paths": rows,
        "changes": {key: contrast(obs["memory"], v) for key, v in obs.items()},
        "versus_none": {key: contrast(v, obs["mask"]) for key, v in obs.items()},
        "reports": reports,
        "choices": options(obs),
    }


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
            fixed = child("train", seed, 0)
            adaptive = child("train", seed, 1)
            assert fixed["params"][:-1] == adaptive["params"][:-1]
            assert fixed["params"][-1] == adaptive["params"][-1][:1]
            trained[seed] = fixed, adaptive
        model = trained[seed][int(arm not in DOSES)]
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
                    assert item[1][:9] == result["memory"][1][:9]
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
