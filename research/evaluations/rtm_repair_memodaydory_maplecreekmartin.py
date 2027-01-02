"""Correct the evidence for routing only after the last confirmation."""

import json
import subprocess
import sys
from copy import copy
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
from rtm_repair_memodaydory_hollycreekauk import Ledger, winner
from rtm_repair_memodaydory_ivorycliffwren import (
    allocation,
    c,
    cal,
    contrast,
    d,
    dp,
    env,
    execute,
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
    screened,
    shared,
    snapshot,
    t,
    tables,
    u,
    unpack,
)
from rtm_repair_memodaydory_whiteridgegull import evidence, rescore, train

SEEDS = range(233101001, 233101005)

CPU = range(233133001, 233133004)
ARMS = ("memory", "direct", "expanded", "external", "fixed", "four", "learned")
CONTROLS = ARMS + ("balanced", "inverse", "uniform", "negative", "output", "stale")
SIZES = (256, 1024)


class Record:
    def __init__(self, seed, k, arm):
        R, _, M, _, ask, _ = inferred.device(seed, k, True)
        x, r, y = u.collect(seed, R, ask, 768, 6)
        count = (1, 64, 192, 320)[
            shared.fresh(seed - 100 * k, 53).permutation(8)[k] // 2
        ]
        ids = shared.fresh(seed, 51).permutation(768)[:count]
        dirty = y.copy()
        dirty[ids] *= -1
        self.R, self.M, self.x, self.r, self.ids = R, M, x, r, ids
        self.log = Ledger(R, M, (x, r, dirty))
        self.revisions = (dirty[ids], y[ids])
        self.external = arm == "external"
        self.phase = 0

    def change(self, step, check):
        assert step == self.phase + 1 and step <= 3
        self.phase = step
        sel = self.ids[::-1] if step == 2 else self.ids
        if self.external or check:
            y = self.log.y.copy()
            y[self.ids] = self.revisions[step % 2]
            full = Ledger(self.R, self.M, (self.x, self.r, y))
        if self.external:
            self.log = full
        else:
            self.log.flip(sel)
        if check:
            np.testing.assert_array_equal(self.log.C, full.C)
            np.testing.assert_array_equal(self.log.y, full.y)
        return winner(self.log.C)


def collect(seed, k, arm, policy, u0, trace=None):
    R0, F0, bad, clean, ids = recent.incident(seed, k)
    log = group.Compact(R0, F0, bad)
    book = Record(seed, k, arm)
    first = winner(book.log.C)
    R, F, M, law, ask, _ = inferred.device(seed, k)
    obs, held, _ = shared.observations(seed, R, ask)
    assert len(book.log.y) == 768 and len(obs[-1]) == 384 and not held[obs[1]].any()
    feat = gates.Features(R, M, obs, arm == "expanded")
    start = now()
    score = evidence(feat, first, "expanded" if arm == "expanded" else "memory", seed)
    take = score > float(policy[0][0])
    gate_cost = now() - start
    old = execute(feat, first, F, M, "four" if take else "fixed")
    bundle = (book, feat, first, M, score)
    return (
        log,
        (ids, bad.ravel()[ids], clean.ravel()[ids]),
        R,
        F,
        old,
        gate_cost,
        law,
        held,
        len(obs[-1]),
        take,
        bundle,
    )


def revise(seed, arm, policy, F, bundle, first, old, take):
    _, feat, orig, M, score = bundle
    same = first[0] == orig[0] and np.array_equal(first[1], orig[1])
    if arm == "stale":
        return take, score, old, old
    if arm in ("fixed", "four", "uniform", "learned"):
        decision = take if arm == "learned" else arm != "fixed"
        value = score
    else:
        value = (
            score if same and arm != "balanced" else evidence(feat, first, arm, seed)
        )
        decision = value > float(policy[0][0])
        if arm == "inverse":
            decision = not decision

    def apply(flag):
        if same and flag == take and arm != "external":
            return old
        return execute(feat, first, F, M, "four" if flag else "fixed")

    if arm == "uniform":
        signal = execute(feat, first, F, M, "uniform")
    else:
        signal = apply(decision)
    if arm == "negative":
        signal = -signal
    local = apply(False) if arm == "output" and decision else signal
    return decision, value, signal, local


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
    reply = probes.audit(ctx[3], ids, kind)
    no, yes = [np.stack([p[j] for p in choices])[kind, ids] for j in (1, 2)]
    change_u = v.u.copy()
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
            if j != 2:
                support = book.change(j, check)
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
            take, value, signal, local = revise(
                seed, arm, policy, F, bundle, support, old, take0
            )
            pick.fill(not take or arm == "output")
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
            if arm == "output" and j % 2 and take:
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
            snapshot(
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
        edit = [
            len(book.ids),
            int(np.count_nonzero(book.log.y[book.ids])),
            int(orig[0] != support[0]),
            int(not np.array_equal(orig[1], support[1])),
            int(score != value),
            int(take0 != take),
            int(take0),
            int(take),
        ]
        link.extend([score, take, value])
        link.extend(
            [
                actions,
                late,
                reply,
                req,
                snapshot([carry, history[0][0], history[0][1], history[1][1]]),
                edit,
                snapshot([local]),
            ]
        )
    if trace is not None:
        trace.extend([evaluated, 12 * int(req.sum())])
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
    if not baseline[-1]:
        assert baseline == rows["output"]
    assert rows["output"][2:] == baseline[2:]
    assert all(r[1][:9] == baseline[1][:9] for r in rows.values())
    assert rows["output"][-1] == baseline[-1]
    for arm in ("balanced", "inverse", "learned"):
        assert rows[arm] == rows["four" if rows[arm][-1] else "fixed"]
    for it in rows.values():
        assert it[1][-1] == 384 and it[1][5] <= it[1][4] and it[7][0] >= it[7][1]
        assert it[7][0] == baseline[7][0]
        np.testing.assert_array_equal(
            np.subtract(it[3], it[2]), np.subtract(it[4], it[5])
        )


def trial(seed, k, n, model):
    rows = {}
    observed = {}
    trace = {}
    for arm in CONTROLS:
        facts = []
        detail = []
        out = episode(seed, k, n, *model, arm, True, link=facts, details=detail)[0]
        rows[arm] = out
        observed[arm] = detail
        trace[arm] = facts
    audit(rows)
    assert trace["fixed"][9] == trace["output"][9]
    assert trace["memory"][8] == trace["expanded"][8] == trace["external"][8]
    assert trace["memory"][2] == trace["expanded"][2]
    for side in trace:
        assert trace[side][7] == trace["fixed"][7]
        for j in (3, 4, 5, 6):
            np.testing.assert_array_equal(trace[side][j], trace["memory"][j])
    np.testing.assert_array_equal(observed["memory"][0], observed["output"][0])
    return {
        "paths": rows,
        "changes": {
            key: contrast(observed["memory"], v) for key, v in observed.items()
        },
        "edit": trace["memory"][8],
        "threshold": float(model[-1][0][0]),
        "margin": [trace[k][2] for k in ("memory", "balanced", "learned")],
    }


def batch(seed):
    fit = train(seed)
    model = unpack(fit["params"])
    data = [trial(seed + 100 * k, k, 256, model) for k in range(8)]
    return [data, allocation(data), fit["quality"]]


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
            assert len(parts) == 9 and min(parts) > 0 and len(info) == 7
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
                for key in ("memory", "learned"):
                    assert result[key] == result["four" if result[key][-1] else "fixed"]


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
