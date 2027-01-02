"""Keep probe count constant while reallocating across pairs after a correction."""

import json
import subprocess
import sys
from copy import copy
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
from rtm_repair_memodaydory_ivorycliffwren import (
    c,
    cal,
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
    q,
    s,
    screened,
    snapshot,
    t,
    tables,
    u,
    unpack,
)
from rtm_repair_memodaydory_maplecreekmartin import collect, revise
from rtm_repair_memodaydory_whiteridgegull import rescore, train

SEEDS = range(234101001, 234101005)


CPU = range(234133001, 234133004)
SIZES = (256, 1024)
ARMS = ("memory", "direct", "expanded", "external", "fixed", "four", "late")
CONTROLS = ARMS + (
    "oldread",
    "earlyold",
    "mask",
    "latemask",
    "output",
    "replay",
    "uniform",
    "negative",
    "original",
    "paired",
    "joint",
)
DELAYED = ("late", "oldread", "latemask", "output", "original")
LATE_READ = ("earlyold", "oldread")


def worlds():
    # Selector learns sensor location only. Both worlds have identical public history.
    table = []
    for useful in (False, True):
        counts = []
        for early in (False, True):
            score = 0
            for truth in (0, 1):
                record = 0
                if early:
                    record = 1
                selected = record
                reply = truth if useful and selected == 1 else 0
                if not early:
                    record = 1
                guess = reply if selected == record else 0
                score += int(guess == truth)
            counts.append(score)
        table.append(counts)
    assert table == [[1, 1], [1, 2]]
    return table


def forecast(v, op, wt, S, refs, eligible, choices, dense=False):
    pub = g.public(v)
    if dense:
        pure = v._replace(u=np.ones_like(v.u))
        z = layer.factors(pure, op, wt)

        def project(T):
            scores = layer.expand(pure, z, T, np.ones(len(pub), bool))
            row = np.arange(len(pub))
            p = scores[row, pub].copy()
            scores[row, pub] = -np.inf
            return p, scores.max(1) - p
    else:
        rows = fusion.aggregate(v, op, wt, S.shape[1])

        def project(T):
            return fusion.project(rows, T, pub)[:2]

    p, diff = project(S)
    limit = np.minimum.reduce([diff, *(project(t)[1] for t in refs)])

    def mass(u):
        return (
            1.0
            - u
            + u * p
            + np.where(u * (1.0 + limit) > 1.0, u * (1.0 + diff) - 1.0, 0.0)
        )

    base = mass(v.u)
    delta = np.stack(
        [p1 * mass(high) + (1.0 - p1) * mass(low) - base for p1, low, high in choices]
    )
    return delta, base[np.arange(len(pub)) ^ 1]


def proposal(
    v,
    op,
    wt,
    S,
    refs,
    choices,
    active,
    original,
    expanded,
    check,
    pool=True,
    joint=False,
):
    declared = (original.reshape(-1, 2) >= 0).any(1)
    which = active.reshape(-1, 2).any(1) if pool else declared
    pairs = np.flatnonzero(which)
    actions = np.full_like(original, -1)
    if not len(pairs):
        return actions
    index = np.flatnonzero(np.repeat(which, 2))
    vals = []
    for start in range(0, len(index), len(index) if expanded else 256):
        ids = index[start : start + (len(index) if expanded else 256)]
        args = (
            fusion.subset(v, ids),
            op,
            wt[:, ids],
            S,
            refs,
            active[ids],
            fusion.slice_options(choices, ids),
        )
        delta, mate = forecast(*args, expanded)
        if check:
            exact, mate0 = forecast(*args, not expanded)
            np.testing.assert_allclose(delta, exact, atol=1e-12, rtol=0.0)
            np.testing.assert_allclose(mate, mate0, atol=1e-12, rtol=0.0)
        score = delta * (mate if joint else 1.0 + 2.0 * mate)
        score[:, ~active[ids]] = -np.inf
        vals.append(
            np.round(
                score.reshape(len(choices), -1, 2)
                .transpose(1, 0, 2)
                .reshape(len(ids) // 2, -1),
                10,
            )
        )
    flat = np.concatenate(vals)
    top = flat.argmax(1)
    assert np.isfinite(flat.max(1)).all()
    select = np.arange(len(pairs))
    if pool:
        select = np.argsort(-flat.max(1), kind="stable")[: int(declared.sum())]
    chosen = top[select]
    actions[2 * pairs[select] + chosen % 2] = chosen // 2
    return actions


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
        data = revise(seed, arm, policy, F, bundle, support, old, take0)
        return support, data, now() - begin

    delayed = arm in DELAYED
    timing = now()
    if delayed:
        which = old
    else:
        next_first, renewed, write_time = correct()
        which = renewed[2]
    if arm != "original":
        actions = proposal(
            v,
            op,
            wt,
            u.p.route(L, H, which),
            refs,
            choices,
            active,
            original,
            expanded,
            check,
            pool=arm != "paired",
            joint=arm in ("joint", "paired"),
        )
    ids = np.flatnonzero(actions >= 0)
    kind = actions[ids]
    assert len(ids) == len(np.unique(ids // 2)) == int((original >= 0).sum())
    assert active[ids].all()
    selection = now() - timing - (0 if delayed else write_time)
    observed = now()
    reply = probes.audit(ctx[3], ids, kind)
    response_time = now() - observed
    if delayed:
        next_first, renewed, write_time = correct()
    no, yes = [np.stack([p[j] for p in choices])[kind, ids] for j in (1, 2)]
    change_u = v.u.copy()
    if arm not in ("mask", "latemask"):
        change_u[ids] = np.where(reply, yes, no)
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
                else revise(seed, arm, policy, F, bundle, support, old, take0)
            )
            if arm in ("output", "replay", *LATE_READ):
                local = old
            if arm in LATE_READ:
                signal = old
            pick.fill(not (take0 if arm in ("output", "replay", *LATE_READ) else take))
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
            if arm in ("output", "replay") and j % 2:
                base = rescore(vs, z, S, lock, L, H, signal, local)
                if check:
                    np.testing.assert_array_equal(
                        base, layer.conditional(vs, z, u.p.route(L, H, signal), lock)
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
                signal,
                local,
                history[0][0],
                late,
                obs,
                value,
            ]
        )
        if arm in ("replay", "output", *LATE_READ):
            np.testing.assert_array_equal(local, old)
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
    assert baseline == rows["four" if baseline[-1] else "fixed"]
    for key, other in (("memory", "replay"), ("late", "output")):
        assert rows[key][2:] == rows[other][2:]
    assert rows["mask"][3] == rows["latemask"][3]
    for it in rows.values():
        assert it[1][:6] == baseline[1][:6] and it[1][11:] == baseline[1][11:]
        assert it[1][-1] == 384 and it[1][5] <= it[1][4] and it[7][0] >= it[7][1]
        assert it[7][0] == baseline[7][0]
        np.testing.assert_array_equal(
            np.subtract(it[3], it[2]), np.subtract(it[4], it[5])
        )


def compare(left, right, good, alt):
    a, b = left[0], right[0]
    same = (a == b) & (a >= 0)
    np.testing.assert_array_equal(left[1][same], right[1][same])

    def flags(x):
        return (x.reshape(-1, 2) >= 0).any(1)

    one, two = flags(a), flags(b)
    diff = (a != b).reshape(-1, 2).any(1)
    equal = np.repeat(~diff, 2)
    np.testing.assert_array_equal(left[4][equal], right[4][equal])
    np.testing.assert_array_equal(left[5][equal], right[5][equal])
    change = (left[4] != right[4]).reshape(-1, 2)
    rates = [
        int(v.sum())
        for v in (
            one,
            two,
            one & ~two,
            two & ~one,
            diff & one & two,
            diff,
            change[:, 0],
            change[:, 1],
            change.any(1),
        )
    ]
    assert (
        rates[0] == rates[1]
        and rates[2] + rates[3] + rates[4] == rates[5]
        and rates[-1] <= rates[5]
    )

    def metrics(v):
        pairs = v.astype(int).reshape(-1, 2)
        return np.column_stack((pairs, pairs.prod(1)))

    delta = metrics(good) - metrics(alt)
    assert not delta[~diff].any()
    spent = one.astype(int) - two.astype(int)
    assert spent.sum() == 0 and not spent[~diff].any()
    vec, count = np.unique(
        np.column_stack((delta, spent))[diff], axis=0, return_counts=True
    )
    return rates, np.column_stack((vec, count)).tolist()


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
        for j in (2, 3, 9, 10):
            np.testing.assert_array_equal(data[j], trace["memory"][j])
        if key in LATE_READ:
            np.testing.assert_array_equal(data[6], trace["oldread"][7])
        elif key not in ("fixed", "four", "uniform", "negative"):
            np.testing.assert_allclose(data[6], trace["memory"][6], rtol=0, atol=2e-10)
    for arm, others in (
        ("memory", ("earlyold", "mask", "replay")),
        ("late", ("oldread", "latemask", "output")),
    ):
        for name in others:
            for j in (0, 1):
                np.testing.assert_array_equal(trace[name][j], trace[arm][j])
        for j in (4, 5, 8):
            np.testing.assert_array_equal(trace[others[2]][j], trace[arm][j])
        for j in (5, 7, 8):
            np.testing.assert_array_equal(trace[others[0]][j], trace[others[2]][j])
    for j in (4, 5, 8):
        np.testing.assert_array_equal(trace["mask"][j], trace["latemask"][j])
    rates, hist = compare(
        trace["memory"], trace["late"], obs["memory"][0], obs["late"][0]
    )
    return {
        "paths": rows,
        "changes": {key: contrast(obs["memory"], v) for key, v in obs.items()},
        "switch": rates,
        "distribution": hist,
        "route": [
            int(trace["memory"][0].shape[0]),
            float(model[-1][0][0]),
            trace["memory"][11],
        ],
    }


def batch(seed):
    fit = train(seed)
    model = unpack(fit["params"])
    data = [trial(seed + 100 * k, k, 256, model) for k in range(8)]
    return [data, worlds(), fit["quality"]]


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
                assert (
                    result["memory"]
                    == result["four" if result["memory"][-1] else "fixed"]
                )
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
