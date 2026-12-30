"""Measure conditional projection with common evidence and reversible history."""

import hashlib
import json
import subprocess
import sys
from copy import copy
from pathlib import Path
from time import perf_counter_ns as now
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_mosscreekchat as b
import rtm_repair_memodaydory_willowlakewren as d
import rtm_repair_memodaydory_winterheathswift as c
from rtm_repair_memodaydory_willowlakewren import (
    cal,
    dp,
    env,
    fast,
    fusion,
    g,
    gate,
    gates,
    group,
    h,
    inferred,
    layer,
    m,
    peak,
    probes,
    q,
    recent,
    s,
    shared,
    t,
    u,
)

SEEDS = range(231501001, 231501005)
CPU = range(231533001, 231533004)
ARMS = ("memory", "direct", "expanded", "external", "fixed", "four", "short")
SIZES = (256, 1024)


def collect(seed, k, arm):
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
    obs, _held, _ = shared.observations(seed, R, ask)

    first = gates.history(old["R"], old["M"], past, prior)
    if arm == "four":
        later = a = gates.decode(R, F, M, obs, first, style="four")[0]
        X = 0
    elif arm == "fixed":
        later = a = c.agent.transfer(R, F, M, obs, first)[0]
        X = 0
    else:
        later, a, X, _, _ = c.mixed(seed, first, R, F, M, obs, arm == "expanded")
    records = (*past, M, *obs)
    return (
        log,
        (ids, bad.ravel()[ids], clean.ravel()[ids]),
        R,
        F,
        (later, a),
        X,
        law,
        records,
    )


def snapshot(seq):
    ret = hashlib.sha256()
    for z in seq:
        arr = np.asarray(z)
        ret.update(str((arr.dtype, arr.shape)).encode())
        ret.update(arr.tobytes())
    return ret.hexdigest()


def tables(P, F, fit):
    L, H = u.p.branches(P, fit)
    refs = (m.layer(P, fit[1][2]), np.where(F[..., fit[0], None], H, L), P)
    return L, H, refs


def rank(u, pub, m, unsafe, p, d, label, lead, prospects, price=0.001, eps=fusion.EPS):
    m = np.minimum(m, d)

    def value(b):
        threshold = b * (1.0 + m) - 1.0
        unsafe[:] |= abs(threshold) <= eps
        return 1.0 - b + b * p + np.where(threshold > 0, b * (d + 1.0) - 1.0, 0.0)

    base = value(u)
    mate = base[np.arange(len(base)) ^ 1]
    free = u * (m + 1.0) > 1.0
    chosen = np.where(free, label, pub)
    gap = np.where(free, np.minimum(u * lead, u * (d + 1.0) - 1.0), 1.0)
    unsafe |= (gap * mate <= eps) | (base * mate <= eps)
    gain = np.stack(
        [
            (a * value(high) + (1.0 - a) * value(low) - base) * mate
            for a, low, high in prospects
        ]
    )
    gain[:, ~free] = -1.0
    flat = (
        gain.T.reshape(len(u) // 2, 2, -1).transpose(0, 2, 1).reshape(len(u) // 2, -1)
    )
    top = flat.argmax(1)
    i = np.arange(len(top))
    best = flat[i, top]
    flat[i, top] = -np.inf
    trouble = (
        unsafe.reshape(-1, 2).any(1)
        | (abs(best - price) <= eps)
        | ((best >= price) & (best - flat.max(1) <= eps))
    )
    return chosen, top, best - price, trouble


def screened(v, op, wt, S, refs, req, choices, record):
    pub = g.public(v)
    parent = pub.copy()
    actions = np.full(len(req), -1)
    ix = np.flatnonzero(c.eligible(v, req))
    skipped = (int(req.sum()) - len(ix)) // 2
    extra = 0
    elapsed = 0
    for offset in range(0, len(ix), 256):
        a = ix[offset : offset + 256]
        sub = fusion.subset(v, a)
        start = now()
        z = fusion.aggregate(sub, op, wt[:, a], S.shape[1])
        margins = np.stack([fusion.project(z, T, pub[a], False) for T in refs])
        minimum = margins.min(0)
        unsafe = (abs(sub.u * (1 + margins) - 1) <= fusion.EPS).any(0)
        good = (sub.u * (1 + minimum) < 1 - 1e-9) & ~unsafe
        safe = good.reshape(-1, 2).all(1)
        extra += int(safe.sum())
        j = np.flatnonzero(~np.repeat(safe, 2))
        elapsed += now() - start
        if not len(j):
            continue
        idx = a[j]
        stats = fusion.project(z[:, j], S, pub[idx])
        chosen, top, profit, risky = rank(
            v.u[idx],
            pub[idx],
            minimum[j],
            unsafe[j],
            *stats,
            fusion.slice_options(choices, idx),
        )
        parent[idx] = chosen
        accept = (profit > 1e-12) & ~risky
        take = idx[2 * np.flatnonzero(accept) + top[accept] % 2]
        actions[take] = top[accept] // 2
        if risky.any():
            ids = idx[np.repeat(risky, 2)]
            raw, k, t0, _ = fusion.reference(
                fusion.subset(v, ids),
                op,
                wt[:, ids],
                S,
                refs,
                np.ones(len(ids), bool),
                fusion.slice_options(choices, ids),
            )
            parent[ids] = raw
            actions[ids[k]] = t0
    record.extend([elapsed, skipped, extra])
    return parent, actions


def episode(
    seed, k, n, trained, settings, policy, arm, check=False, trace=None, link=None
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
    log, change, P, F, signals, X, law2, records = collect(seed, k, arm)
    assert len(records[-1]) == 384
    read = log.refit if arm == "external" else log.fit
    prior = read()
    L, H, refs = tables(P, F, prior)
    initial = np.full(2 * n, arm != "four", bool)
    stamp.append(now())
    expanded = arm == "expanded"
    paths, open0 = c.dispatch(v, op, L, H, signals, initial, prob, False)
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
    S = u.p.route(L, H, signals[1])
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
    pick = np.full(len(req), arm == "fixed", bool)
    ix = np.flatnonzero(req)
    cap = max(1, len(ix)) if expanded else 256
    blocks = [ix[pos : pos + cap] for pos in range(0, len(ix), cap)]
    reply = probes.audit(ctx[3], ids, kind)
    no, yes = [np.stack([p[j] for p in choices])[kind, ids] for j in (1, 2)]
    change_u = v.u.copy()
    change_u[ids] = np.where(reply, yes, no)
    viewed = v._replace(u=change_u)
    stamp.append(now())
    history = []
    carry = np.zeros(len(req), bool)
    for j in range(4):
        if j:
            for step in (3, 2, 1) if j == 2 else (1, 2, 3):
                d.edit(log, change, step, j == 2, j - 1)
            fit = read()
            L, H, refs = tables(P, F, fit)
        else:
            fit = prior
        if check:
            exact = log.refit()
            assert exact[0] == fit[0]
            np.testing.assert_allclose(fit[1], exact[1], rtol=0, atol=2e-12)
        out = first.copy()
        locked = np.zeros(len(req), bool)
        S = u.p.route(L, H, signals[0])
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
                base, lock = refout, reflock
            else:
                z = layer.factors(vs, op, wt[:, ix])
                active = np.ones(len(ix), bool)
                lock = carry[ix].copy() if j % 2 else np.zeros(len(ix), bool)
                for tab in refs:
                    lock |= g.vote(layer.expand(vs, z, tab, active)) == pub[ix]
                base = layer.conditional(vs, z, S, lock)
                if check:
                    np.testing.assert_array_equal(base, refout)
                    np.testing.assert_array_equal(lock, reflock)
            out[ix] = base
            locked[ix] = lock
        if j == 0:
            carry = req & ((out == pub) | (before == pub))
        current = (
            out,
            locked,
            fit[0],
            np.array(fit[1]),
            snapshot([log.events, log.count]),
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
        link.extend([actions, change_u, history[1][0], req, ids, reply])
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
            len(records[-1]),
        )
    ]

    def gains(a, b0):
        return [int((a[j::2] & ~b0[j::2]).sum()) for j in (0, 1)] + [
            int((a.reshape(-1, 2).all(1) & ~b0.reshape(-1, 2).all(1)).sum())
        ]

    item = [
        digest,
        calls,
        q.hits(right),
        q.hits(final),
        gains(final, right),
        gains(right, final),
        types,
    ]
    return item, np.diff(stamp + [now()]).tolist()


def train(seed):
    before = peak()
    start = now()
    fitted = d.fit_shared(seed)
    coef, (typ, base, op) = fitted
    params = d.tune(seed, fitted, "four")
    base_time = now() - start
    policy = []
    quality = []
    data = [
        coef.tolist(),
        typ.rate,
        typ.table.tolist(),
        d.pack(base),
        d.pack(op),
        params,
        policy,
    ]
    return {
        "before": before,
        "peak": peak(),
        "fit": now() - start,
        "setup": base_time,
        "quality": quality,
        "params": data,
    }


def unpack(data):
    coef, rate, table, base, op, params, par = data
    trained = (
        np.asarray(coef),
        (d.b.c.Model(rate, np.asarray(table)), d.unpack(base), d.unpack(op)),
    )
    return (*d.compiled("memory", trained, params), [np.asarray(j) for j in par])


def linked(root, k, n, model):
    seed = root + 100 * k
    trace = []
    stats = episode(seed, k, n, *model, "memory", True, link=trace)[0]
    actions, _, answer, req, ids, reply = trace
    prof = []
    par = [np.zeros(13)] * 4, [0] * 9
    c.trial(seed, k, model[0], c.core.sensor.learn(root), par, n, profile=prof)
    np.testing.assert_array_equal(prof[0], actions)
    np.testing.assert_array_equal(prof[1][ids], reply)
    np.testing.assert_array_equal(prof[2][req], answer[req])
    return stats[0]


def batch(seed):
    model = unpack(train(seed)["params"])
    records = []
    for k in range(8):
        result = {}
        for arm in ARMS:
            result[arm] = episode(seed + 100 * k, k, 256, *model, arm, check=True)[0]
        compare(result)
        records.append(result)
    assert linked(seed, 0, 256, model) == records[0]["memory"][0]
    return records


def compare(result):
    for arm in ("direct", "expanded", "external"):
        assert result[arm] == result["memory"], arm
    assert result["fixed"][1][:6] == result["memory"][1][:6]
    assert result["short"] == result["memory"]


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


MODES = ("influence", "refit", "rank", "opposite", "baseline")


def trace_review(s, k):
    book = b.Archive(s, k)
    R, _, M, _, ask, _ = book.device(s, k, True)
    events = u.collect(s, R, ask, 768, 6)
    x, _r, y = events
    R1, F1, M1, _, ask1, _ = inferred.device(s, k)
    obs, _, _ = shared.observations(s, R1, ask1)
    edge0 = b.views(s, k, R1)
    out = {}
    eq = {}
    for j in range(5):
        key = MODES[(s + k + j) % 5]
        book.reads = {}
        from contextlib import nullcontext

        ctx = (
            patch.object(
                b,
                "bounded",
                lambda log, seq, full, summary, route: b.influence(log, seq, full),
            )
            if key == "baseline"
            else nullcontext()
        )
        t0 = now()
        seq = b.order(s, book.suspect)
        t1 = now()
        with ctx:
            idx, clean, _, _, times, log = b.sequence_review(
                book,
                R,
                M,
                events,
                seq,
                "influence" if key in ("refit", "baseline") else key,
                (R1, F1, M1, obs),
                edge0,
                full=key == "refit",
            )
        times[0] += t1 - t0
        stamp = now()
        remaining = np.setdiff1d(seq, idx)
        _, _, num, den = b.trust(x, y, idx, remaining, clean)
        adjusted = b.revised(log, remaining, num, den, key == "refit")
        b.winner(adjusted)
        times[2] += now() - stamp
        total = now() - t0
        diff = len(idx[clean != y[idx]])
        assert total >= sum(times) and sum(book.reads.values()) == 64
        out[key] = [*times, total, 64, int(clean.nbytes), diff]
        eq[key] = (idx, adjusted)
    for lhs, rhs in zip(eq["baseline"], eq["influence"], strict=True):
        np.testing.assert_array_equal(lhs, rhs)
    for lhs, rhs in zip(eq["influence"], eq["refit"], strict=True):
        np.testing.assert_array_equal(lhs, rhs)
    return out


def measure():
    models = {}
    output = []
    for seed, n, arm in schedule():
        if seed not in models:
            models[seed] = child("train", seed)
        trained = models[seed]
        item = child("worker", seed, n, arm, data=trained["params"])
        item["training"] = {k: v for k, v in trained.items() if k != "params"}
        output.append(item)
    for seed in CPU:
        import rtm_repair_memodaydory_birchpondtern as probe_a

        target = next(r for r in output if r["seed"] == seed)
        target["review"] = [trace_review(seed + 100 * k, k) for k in range(8)]
        target["probe"] = []
        for k in range(8):
            probe_a.device(seed + 80 + 100 * k, k, k % 4, target["probe"])
        for n in SIZES:
            row = next(
                r
                for r in output
                if r["seed"] == seed and r["n"] == n and r["arm"] == "memory"
            )
            row["linked"] = linked(seed, 0, n, unpack(models[seed]["params"]))
            assert row["linked"] == row["rows"][0][0][0]
    verify(output)
    return output


def verify(rows):
    assert [(r["seed"], r["n"], r["arm"]) for r in rows] == list(schedule())
    for r in rows:
        t = r["training"]
        if r["arm"] == "memory":
            assert r["linked"] == r["rows"][0][0][0]
        if "probe" in r:
            assert len(r["probe"]) == 160
            for bias, cap, mode, dt, obs, n0 in r["probe"]:
                assert obs == cap and mode in range(5) and dt > 0 and n0 <= 192
        assert len(r["diag"]) == 8
        for (_, parts), record in zip(r["rows"], r["diag"], strict=True):
            assert (
                record[1] <= record[0] <= parts[3]
                and record[2] <= parts[1]
                and len(record) == 5
                and min(record) >= 0
            )
        assert t["fit"] >= t["setup"] > 0 and t["peak"] >= t["before"] > 0
        assert not t["quality"]
        assert r["peak"] >= r["before"] > 0 and len(r["rows"]) == 8 and r["prepare"] > 0
        assert r["total"] >= r["prepare"] + sum(sum(v) for _, v in r["rows"])
        for item, parts in r["rows"]:
            assert len(parts) == 9 and min(parts) > 0
            digest, calls, left, right, better, worse, types = item
            assert len(digest) == 64 and calls[-1] == 384
            assert calls[0] + calls[1] <= 2 * r["n"] and calls[1] >= max(calls[2:4])
            assert r["n"] >= calls[4] >= calls[5] >= max(calls[6:8])
            assert calls[4] >= max(calls[8:11])
            assert all(
                y - x == a0 - b0
                for x, y, a0, b0 in zip(left, right, better, worse, strict=True)
            )
            assert [sum(v[i] for v in types) for i in range(4)] == [
                2 * r["n"],
                sum(left[:2]),
                sum(better[:2]),
                sum(worse[:2]),
            ]
    for seed in CPU:
        checks = [r["review"] for r in rows if r["seed"] == seed and "review" in r]
        assert len(checks) == 1 and len(checks[0]) == 8
        for reg in checks[0]:
            assert set(reg) == set(MODES)
            assert reg["influence"][4:] == reg["refit"][4:] == reg["baseline"][4:]
            for z in reg.values():
                assert sum(z[:3]) <= z[3] and z[4] == 64
        for n in SIZES:
            subset = [r for r in rows if (r["seed"], r["n"]) == (seed, n)]
            assert len(subset) == len(ARMS)
            for k in range(8):
                result = {r["arm"]: r["rows"][k][0] for r in subset}
                compare(result)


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
