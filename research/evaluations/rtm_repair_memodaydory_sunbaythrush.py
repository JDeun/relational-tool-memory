"""Compare joint action planning, exact pruning and a learned early exit."""

import hashlib
import json
import subprocess
import sys
from copy import copy
from pathlib import Path
from time import perf_counter_ns as now
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_snowpinegull as c
import rtm_repair_memodaydory_swanbrooktern as b
import rtm_repair_memodaydory_willowlakewren as d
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

SEEDS = range(227501001, 227501005)
CPU = range(227533001, 227533004)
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
        f = gates.decode(R, F, M, obs, first, style="four")[0]
        a, X = f, None
    else:
        f, a, _, _, X = c.design(R, F, M, obs, first)
    records = (*past, M, *obs)
    return (
        log,
        (ids, bad.ravel()[ids], clean.ravel()[ids]),
        R,
        F,
        (f, a),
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


def partition(select, req, expanded):
    assert np.array_equal(select[::2], select[1::2])
    for flag in (0, 1):
        use = req & (select == flag)
        if not expanded and not use.any():
            continue
        idx = np.flatnonzero(req if expanded else use)
        if not len(idx):
            continue
        assert np.array_equal(idx[::2] ^ 1, idx[1::2])
        yield flag, idx, use[idx]


def tables(P, F, fit):
    L, H = u.p.branches(P, fit)
    refs = (m.layer(P, fit[1][2]), np.where(F[..., fit[0], None], H, L), P)
    return L, H, refs


def episode(seed, k, n, trained, settings, policy, arm, check=False):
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
    if arm == "short":
        arm = "four" if policy[1].item() <= 0 else "memory"
    log, change, P, F, signals, X, law2, records = collect(seed, k, arm)
    assert len(records[-1]) == 384
    read = log.refit if arm == "external" else log.fit
    prior = read()
    L, H, refs = tables(P, F, prior)
    if arm == "four":
        score = np.zeros(n)
    else:
        score = (
            (X @ policy[0])
            .reshape(2, -1)[:, v.labels]
            .mean((0, 2))
            .reshape(-1, 2)
            .mean(1)
        )
    initial = np.repeat(np.round(score, 10) > 0, 2)
    stamp.append(now())
    expanded = arm == "expanded"
    paths, open0 = c.dispatch(v, op, L, H, signals, initial, prob, expanded)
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
    pick = initial.copy()
    del paths, stats
    stamp.append(now())
    choices = choose(ctx[3], model[0], v.u)
    actions = np.full(len(req), -1)
    pub = g.public(v)
    before = pub.copy()
    if expanded:
        pick, _, _ = c.pick(v, op, wt, L, H, refs, signals, req, choices, initial, True)
    blocks = list(partition(pick, req, expanded))
    for flag, ix, keep in blocks:
        vs = fusion.subset(v, ix)
        S = u.p.route(L, H, signals[flag])
        base, ii, aa, profit = fusion.fused(
            vs,
            op,
            wt[:, ix],
            S,
            refs,
            np.ones(len(ix), bool),
            fusion.slice_options(choices, ix),
        )
        actions[ix[ii[keep[ii]]]] = aa[keep[ii]]
        before[ix[keep]] = base[keep]
        if arm not in ("memory", "direct", "external") or not len(ii):
            continue
        # Without a first offer the budget cannot be conserved by switching.
        rows = ix[(2 * (ii // 2)[:, None] + np.arange(2)).ravel()]
        other = u.p.route(L, H, signals[1 - flag])
        parent, loc, act2, reward = fusion.fused(
            fusion.subset(v, rows),
            op,
            wt[:, rows],
            other,
            refs,
            np.ones(len(rows), bool),
            fusion.slice_options(choices, rows),
        )
        pos = loc // 2
        change0 = ((aa[pos] != act2) | (ii[pos] % 2 != loc % 2)) & (
            np.round(reward - profit[pos], 10) > 0
        )
        if change0.any():
            dst = loc[change0]
            both = (2 * (dst // 2)[:, None] + np.arange(2)).ravel()
            actions[ix[ii[pos[change0]]]] = -1
            actions[rows[dst]] = act2[change0]
            pick[rows[both]] = not flag
            before[rows[both]] = parent[both]
    blocks = list(partition(pick, req, expanded))
    ids = np.flatnonzero(actions >= 0)
    kind = actions[ids]
    assert len(ids) == len(np.unique(ids // 2)) and np.all(before[ids] != pub[ids])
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
        for flag, ix, keep in blocks:
            vs = fusion.subset(viewed, ix)
            S = u.p.route(L, H, signals[flag])
            base, lock = layer.constrained(vs, op, S, refs, wt[:, ix], False)
            if j % 2:
                lock |= carry[ix]
                base = layer.conditional(vs, layer.factors(vs, op, wt[:, ix]), S, lock)
            out[ix[keep]] = base[keep]
            locked[ix[keep]] = lock[keep]
        if j == 0:
            carry = req & ((out == pub) | (before == pub))
        history.append(
            (out, locked, fit[0], np.array(fit[1]), snapshot([log.events, log.count]))
        )
        if j > 1:
            assert all(
                np.array_equal(a, b0)
                for a, b0 in zip(history[j - 2], history[j], strict=True)
            )
        stamp.append(now())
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
            (initial != pick).sum() // 2,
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


def train(seed, learn=True):
    before = peak()
    start = now()
    fitted = d.fit_shared(seed)
    coef, (typ, base, op) = fitted
    params = d.tune(seed, fitted, "four")
    base_time = now() - start
    if learn:
        values, quality = c.train(seed, fitted, params[1])
        policy = [values[0].tolist(), float(values[3][0])]
    else:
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
        "skip": bool(learn and policy[1] <= 0),
        "params": data,
    }


def unpack(data):
    coef, rate, table, base, op, params, par = data
    trained = (
        np.asarray(coef),
        (d.b.c.Model(rate, np.asarray(table)), d.unpack(base), d.unpack(op)),
    )
    return (*d.compiled("memory", trained, params), [np.asarray(j) for j in par])


def batch(seed):
    model = unpack(train(seed)["params"])
    records = []
    for k in range(8):
        result = {}
        for arm in ARMS:
            result[arm] = episode(seed + 100 * k, k, 256, *model, arm, check=True)[0]
        result["skip"] = bool(model[-1][1] <= 0)
        assert result["short"] == result["four" if result["skip"] else "memory"]
        compare(result)
        records.append(result)
    return records


def compare(result):
    for arm in ("direct", "expanded", "external"):
        assert result[arm] == result["memory"], arm
    assert result["fixed"][1][:6] == result["memory"][1][:6]
    assert result["short"] in (result["memory"], result["four"])


def study(seeds):
    return [batch(s) for s in seeds]


def worker(seed, n, arm):
    before = peak()
    start = now()
    model = unpack(json.load(sys.stdin))
    prepared = now()
    rows = []
    for k in range(8):
        rows.append(episode(seed + 100 * k, k, n, *model, arm))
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


MODES = ("influence", "refit", "rank", "opposite")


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
    for j in range(4):
        key = MODES[(s + k + j) % 4]
        book.reads = {}
        t0 = now()
        seq = b.order(s, book.suspect)
        t1 = now()
        idx, clean, _, _, times, log = b.sequence_review(
            book,
            R,
            M,
            events,
            seq,
            "influence" if key == "refit" else key,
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
    for lhs, rhs in zip(eq["influence"], eq["refit"], strict=True):
        np.testing.assert_array_equal(lhs, rhs)
    return out


def measure():
    models = {}
    output = []
    for seed, n, arm in schedule():
        if seed not in models:
            short = child("train", seed, 0)
            both = child("train", seed, 1)
            assert short["params"][:-1] == both["params"][:-1]
            models[seed] = short, both
        trained = models[seed][int(arm != "four")]
        item = child("worker", seed, n, arm, data=trained["params"])
        item["training"] = {k: v for k, v in trained.items() if k != "params"}
        output.append(item)
    for seed in CPU:
        next(r for r in output if r["seed"] == seed)["review"] = [
            trace_review(seed + 100 * k, k) for k in range(8)
        ]
    verify(output)
    return output


def verify(rows):
    assert [(r["seed"], r["n"], r["arm"]) for r in rows] == list(schedule())
    for r in rows:
        t = r["training"]
        assert t["fit"] >= t["setup"] > 0 and t["peak"] >= t["before"] > 0
        assert len(t["quality"]) == (0 if r["arm"] == "four" else 9)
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
            assert reg["influence"][4:] == reg["refit"][4:]
            for z in reg.values():
                assert sum(z[:3]) <= z[3] and z[4] == 64
        for n in SIZES:
            subset = [r for r in rows if (r["seed"], r["n"]) == (seed, n)]
            assert len(subset) == len(ARMS)
            for k in range(8):
                result = {r["arm"]: r["rows"][k][0] for r in subset}
                short = next(r for r in subset if r["arm"] == "short")
                assert (
                    result["short"]
                    == result["four" if short["training"]["skip"] else "memory"]
                )
                compare(result)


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
