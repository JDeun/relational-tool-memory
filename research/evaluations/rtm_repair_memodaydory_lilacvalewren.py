"""Measure three public constraints, target interventions and exact projected decisions."""

import json
import resource
import subprocess
import sys
from copy import copy
from pathlib import Path
from time import perf_counter_ns as now
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_ashenridgerail as dp
import rtm_repair_memodaydory_cedarfieldchat as gate
import rtm_repair_memodaydory_dawnwillowgull as probe_model
import rtm_repair_memodaydory_dewbrookwren as u
import rtm_repair_memodaydory_greyforestchat as layer
import rtm_repair_memodaydory_heatherbrooklark as fast
import rtm_repair_memodaydory_newmeadowgull as stopper
import rtm_repair_memodaydory_pineduskfinch as m
import rtm_repair_memodaydory_rainstonechat as net
from rtm_repair_memodaydory_ashenridgerail import base as env
from rtm_repair_memodaydory_ashenridgerail import cal
from rtm_repair_memodaydory_ebonyheathtern import a, b, c
from rtm_repair_memodaydory_heatherbrooklark import d as route
from rtm_repair_memodaydory_heatherbrooklark import g, h, s, t
from rtm_repair_memodaydory_mistfordfinch import q
from rtm_repair_memodaydory_tidewindheron import storage

SEEDS = range(203301001, 203301005)
CPU = range(203333001, 203333004)
ARMS = (
    "memory",
    "direct",
    "dense",
    "replay",
    "external",
    "always",
    "source",
    "gain",
)


def name(arm):
    return "shared"


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


CLOCK = np.zeros(5, dtype=np.int64)


def fit_one(seed, k, trained):
    est = cal.select(cal.portfolio(seed, k), trained)["memory"]
    with patch.object(gate.base, "table", probe_model.w.c.isolated.first):
        theta = gate.train(seed, k, trained, est)
    idx, params = probe_model.w.experience(seed, k, 0.45)
    return est.tolist(), theta, idx, np.asarray(params).tolist()


def tune(seed, trained, kind):
    state = stopper.train(seed)
    return (
        [fit_one(seed + 100 * k, k, trained) for k in range(8)],
        [v.tolist() if isinstance(v, np.ndarray) else v for v in state],
    )


def compiled(arm, trained, params):
    items, state = params
    model = (*map(np.asarray, state[:3]), state[-1])
    return trained, [
        (np.asarray(est), theta, idx, np.asarray(params0), model)
        for est, theta, idx, params0 in items
    ]


def collect(seed, k, state):
    prior, past = u.past(seed, k)
    R, F, M, law, ask, _ = u.circuit(seed, k)
    rng = u.stream(seed, 10)
    X = rng.choice([False, True], size=(384, 6))
    row = rng.integers(R.shape[0] * R.shape[1], size=384)
    y = ask(X[:192], row[:192])
    obs = (X[:192], row[:192], y)
    f, gate, _ = stopper.features(R, M, obs, prior)
    if stopper.worth(f, state)[0]:
        y = np.r_[y, ask(X[192:], row[192:])]
        obs = X, row, y
        gate = net.fit(R, M, obs, prior)[0]
    z = net.apply(F, gate)
    return R, F, law, (*past, M, X[: len(y)].copy(), row[: len(y)].copy(), y), z


def mechanism(seed, k, history, state):
    R, F, law, records, z = collect(seed, k, state)
    L, H = u.p.branches(R, history)
    S = u.p.route(L, H, z)
    _, others = probe_model.w.tables(R, F, history, None)
    return (
        S,
        law,
        tuple(others[key] for key in ("pooled", "observed", "plain")),
        len(records[-1]),
        (),
        (*records, F, z),
    )


def method(arm):
    if arm in ("memory", "direct"):
        return "stripe"
    return {
        "dense": "raw",
        "replay": "cache",
        "always": "matrix",
        "source": "short",
        "gain": "skip",
        "external": "fast",
    }[arm]


TRACE = np.zeros(4, dtype=np.int64)


def certify(v, tool, wt, table):
    pub = g.public(v)
    z = tool * wt[:, :, None]
    z *= (v.u / z.sum((0, 2)))[None, :, None]
    public = 1.0 - v.u
    upper = np.zeros(len(pub))
    lower = np.zeros(len(pub))
    for j in (0, 1):
        ids = table[j].argmax(1)
        peak = table[j, np.arange(len(ids)), ids]
        high = z[j] * peak[v.labels]
        public += np.sum(z[j] * table[j, v.labels, pub[:, None]], axis=1)
        upper += high.sum(1)
        np.maximum(
            lower, np.max(high * (ids[v.labels] != pub[:, None]), axis=1), out=lower
        )
    eps = (table.shape[-1] + 16) * 1.0e-12
    return public - upper > eps, lower - public > eps


def stripe(v, op, S, tables, wt):
    t0 = now()
    pub = g.public(v)
    ans = pub.copy()
    lock = np.zeros(len(pub), bool)
    tool = h.a.f.channels(v._replace(u=np.ones_like(v.u)), op)
    for T in tables:
        yes, no = certify(v, tool, wt, T)
        lock |= yes
        retry = np.repeat(~(lock | no).reshape(-1, 2).all(1), 2)
        TRACE[:] += np.array([len(pub), yes.sum(), no.sum(), retry.sum()], np.int64)
        if retry.any():
            sub = route.e.subset(v, retry)
            lock[retry] |= (
                g.vote(route.dot(sub, tool[:, retry], wt[:, retry], T)) == pub[retry]
            )
    t1 = now()
    keep = np.repeat(~lock.reshape(-1, 2).all(1), 2)
    if keep.any():
        out = route.dot(route.e.subset(v, keep), tool[:, keep], wt[:, keep], S)
        ans[keep] = dense(pub[keep], lock[keep], out)
    CLOCK[1] += t1 - t0
    CLOCK[2] += now() - t1
    return ans, lock


def bank(arm, v, op, S, tables):
    how = method(arm)
    if how == "cache":
        return tuple(h.project(v, op, R) for R in (*tables, S))
    if how == "matrix":
        return (h.a.f.channels(v._replace(u=np.ones_like(v.u)), op),)
    if how in ("raw", "fast", "stripe"):
        return ()
    refs = tuple(route.prepare(v, op, R) for R in tables)
    if how == "short":
        return (*refs, route.prepare(v, op, S, True))
    if how == "last":
        return (*refs, h.project(v, op, S))
    return refs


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


def shortlist(state, wt, v, S, lock):
    ids, slots, mass, miss, tool = state
    pub = g.public(v)
    scale = c.mix(mass[:, :, None], wt)
    p = c.mix(slots, wt) / scale
    outside = c.mix(miss[:, :, None], wt)[:, 0] / scale[:, 0]
    allowed = np.where(lock[:, None] & (ids != pub[:, None]), 0.0, p)
    peak = allowed.max(1)
    other = peak[np.arange(len(peak)) ^ 1]
    safe = lock | ((peak - outside) * other > 1.0e-12)
    retry = np.repeat(~safe.reshape(-1, 2).all(1), 2)
    out = route.a.g.winner(ids, allowed)
    if retry.any():
        raw = route.dot(route.e.subset(v, retry), tool[:, retry], wt[:, retry], S)
        out[retry] = dense(pub[retry], lock[retry], raw)
    return out


def read(arm, v, op, S, tables, cache, wt, route_state):
    how = method(arm)
    if how == "stripe":
        return stripe(v, op, S, tables, wt)
    t0 = now()
    pub = g.public(v)
    if how == "fast":
        cache = tuple(route.prepare(v, op, R) for R in tables) + (
            route.prepare(v, op, S, True),
        )
    if how == "raw":
        z = layer.factors(v, op, wt)
        allrows = np.ones(len(pub), bool)
        refs = [g.vote(layer.expand(v, z, R, allrows)) for R in tables]
    elif how == "cache":
        refs = [g.vote(c.mix(x, wt)) for x in cache[:3]]
    elif how == "matrix":
        refs = [g.vote(route.dot(v, cache[0], wt, R)) for R in tables]
    else:
        refs = [
            route.read(x, wt, v, R)[0] for x, R in zip(cache[:3], tables, strict=True)
        ]
    lock = np.any(np.stack(refs) == pub, axis=0)
    t1 = now()
    if how == "skip":
        ans = layer.conditional(v, layer.factors(v, op, wt), S, lock)
    elif how in ("short", "fast"):
        ans = shortlist(cache[3], wt, v, S, lock)
    else:
        if how in ("cache", "last"):
            x = c.mix(cache[3], wt)
        elif how == "matrix":
            x = route.dot(v, cache[0], wt, S)
        else:
            x = layer.expand(v, z, S, allrows)
        ans = dense(pub, lock, x)
    t2 = now()
    CLOCK[1] += t1 - t0
    CLOCK[2] += t2 - t1
    return ans, lock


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


def exercise(job, trained, arm, check=False, reads=4):
    assert reads in (1, 2, 4)
    stamp = [now()]
    trained, params = trained
    coef, model = trained
    op = model[2]
    seed = job.seed
    k = seed % 1000 // 100
    est, theta, idx, params0, policy = params[k]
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
    probe_time = now()
    S, law2, tables, count, route_state, records = mechanism(
        seed, k, (idx, params0), policy
    )
    CLOCK[3] += now() - probe_time
    CLOCK[4] += count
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
    t0 = now()
    done = fast.certificate(v.u, tables[2])
    live = req & ~done
    vv = route.e.subset(v, live)
    two = bank(arm, vv, op, S, tables) if live.any() else ()
    CLOCK[0] += now() - t0
    stamp.append(now())
    states = []
    error = 0.0
    for j, flip in enumerate((False, True, False, True)[:reads]):
        context = t.edit(w) if flip else w
        pre = t.state(ctx, trained, context) if flip else r
        base = fast.read(one, pre, v, R)[0] if j else first
        post = np.asarray(c.weights(s.a.h.channel(context, coef2, "memory"), ix, y))
        out = base.copy()
        out[req & done] = g.public(v)[req & done]
        locks = done.copy()
        if live.any():
            out[live], locks[live] = read(
                arm, vv, op, S, tables, two, post[:, live], route_state
            )
        if check:
            orig = c.expand(context, np.minimum(early, 2), ctx[2], coef)
            alt = c.expand(context, ix, y, coef2)
            error = max(
                error, float(abs(alt - post).max()), float(abs(orig - pre).max())
            )
            assert error < 2e-12
            np.testing.assert_array_equal(
                base, g.vote(c.mix(h.project(v, op, R, True), orig))
            )
            if req.any():
                checkview = route.e.subset(v, req)
                expected, _, truth, _, _ = layer.constrained(
                    checkview, op, S, tables, alt[:, req]
                )
                np.testing.assert_array_equal(out[req], expected)
                np.testing.assert_array_equal(locks[req], truth)
        states.append(
            (
                out,
                np.stack((context.z.old.sum(0), locks)),
                np.stack([pre, post]),
                act,
                y,
                base,
            )
        )
        stamp.append(now())
    for left, right in zip(states[:2], states[2:]):
        assert all(np.array_equal(p, q0) for p, q0 in zip(left, right))
    target = np.where(req, h.target(job, seed + 12000, law2), h.target(job, seed, law))
    moved = int(safe.sum())
    if check:
        keep = storage(
            (w.z, w.d, early, ctx[2], R, S, tables, req, act, y, coef2, done, records)
        )
        return (
            [(*z, target) for z in states],
            error,
            [keep, storage((one, two, route_state)), moved],
        )
    hits = q.hits(states[0][0] == target)
    changed = (states[0][0] != states[int(reads > 1)][0]).reshape(-1, 2)
    stamp.append(now())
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
    for arm in ARMS:
        job = route.job(seed, k, n)
        states, v, size = exercise(job, compiled(arm, *coef), arm, True)
        err = max(err, v)
        if arm == "memory":
            ref = states
        if arm in ARMS[1:]:
            for item, base in zip(states, ref):
                np.testing.assert_array_equal(item[0], base[0])
        if arm in ARMS[1:]:
            for nowstate, before in zip(states, ref):
                for pos in (0, 1, 3, 4, 5, 6):
                    np.testing.assert_array_equal(nowstate[pos], before[pos])
                err = max(err, float(abs(nowstate[2] - before[2]).max(initial=0.0)))
        assert err < 2e-12
        y = states[0][6]
        old, new = states[0][0], states[1][0]
        right = old == y
        memory = ref[0][0] == y
        group = []
        for label in (0, 1):
            mask = job._episode.task._type == label
            group.append(
                [
                    int((v & mask).sum())
                    for v in (mask, right, memory & ~right, right & ~memory)
                ]
            )
        data[arm] = [
            int((old != new).sum()),
            int((old != new).reshape(-1, 2).any(1).sum()),
            q.score(y, old, new),
            q.hits(right),
            group,
            a.counts(states[0][3]),
            size,
        ]
    return [data, err]


def batch(seed):
    coef = c.fit(seed + 50)
    params = tune(seed, coef, "learned")
    return [trial(seed + 100 * k, k, (coef, params)) for k in range(8)]


def study(seeds):
    return [batch(s) for s in seeds]


def pack(x):
    return [x.low, x.high, x.kernel.tolist(), x.switch]


def unpack(x):
    return b.e.Fit(x[0], x[1], np.asarray(x[2]), x[3])


def fit_cost(seed, kind):
    before = peak()
    start = now()
    coef, (typ, base, op) = c.fit(seed + 50)
    params = [
        coef.tolist(),
        typ.rate,
        typ.table.tolist(),
        pack(base),
        pack(op),
        tune(seed, (coef, (typ, base, op)), kind),
    ]
    return {
        "before": before,
        "fit": now() - start,
        "peak": peak(),
        "parameters": params,
    }


def worker(seed, n, arm, reads):
    before = peak()
    start = now()
    coeff, rate, table, base, op, params = json.load(sys.stdin)
    jobs = [route.job(seed + 100 * k, k, n) for k in range(8)]
    loaded = now()
    coef = (
        np.asarray(coeff),
        (b.c.Model(rate, np.asarray(table)), unpack(base), unpack(op)),
    )
    coef = compiled(arm, coef, params)
    prepared = now()
    warm = peak()
    rows = [exercise(job, coef, arm, reads=reads) for job in jobs]
    events = [row.pop() for row in rows]
    end = now()
    return {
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
        for n in (128, 1024):
            for p in range(3):
                reads = (1, 2, 4)[(j + p) % 3]
                for i in range(len(ARMS)):
                    yield (
                        seed,
                        n,
                        ARMS[(i + j * 3 + p + int(n == 1024) * 2) % len(ARMS)],
                        reads,
                    )


def measure():
    output = []
    models = {}
    for seed, n, arm, reads in schedule():
        key = seed, name(arm)
        if key not in models:
            models[key] = child("train", seed, key[1])
        train_record = models[key]
        item = child("worker", seed, n, arm, reads, data=train_record["parameters"])
        item.update(
            training={k: v for k, v in train_record.items() if k != "parameters"}
        )
        output.append(item)
    verify(output)
    return output


def verify(rows):
    assert [
        (record["seed"], record["n"], record["arm"], record["reads"]) for record in rows
    ] == list(schedule())
    for record in rows:
        total, yes, no, retry = record["certificates"]
        assert (
            0 <= retry <= total
            and 0 <= yes + no <= total
            and (record["arm"] in ARMS[:2] or total == 0)
        )
        assert record["kernels"][4] % 192 == 0
        assert (
            len(record["kernels"]) == 5
            and min(record["kernels"]) >= 0
            and sum(record["kernels"][:4]) <= record["serve"]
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
            x, y, z, b, h = event
            assert x + y == row[4] and max(b, z) <= y <= h * 2 <= record["n"] * 2
        if record["arm"] in ARMS[1:]:
            ref = next(
                t
                for t in rows
                if t["seed"] == record["seed"]
                and t["n"] == record["n"]
                and t["arm"] == "memory"
                and t["reads"] == record["reads"]
            )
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
