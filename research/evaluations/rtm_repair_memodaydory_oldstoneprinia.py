"""Time learned current actions, ranked projection and three distinct edits."""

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
import rtm_repair_memodaydory_birchhilldove as ranks
import rtm_repair_memodaydory_bluevallelark as probes
import rtm_repair_memodaydory_cedarfieldchat as gate
import rtm_repair_memodaydory_cedarisleauk as nowgate
import rtm_repair_memodaydory_coralbrooklark as recent
import rtm_repair_memodaydory_dawnwillowgull as probe_model
import rtm_repair_memodaydory_dewbrookwren as u
import rtm_repair_memodaydory_greyforestchat as layer
import rtm_repair_memodaydory_heatherbrooklark as fast
import rtm_repair_memodaydory_olivebrooktern as group
import rtm_repair_memodaydory_pineduskfinch as m
from rtm_repair_memodaydory_ashenridgerail import base as env
from rtm_repair_memodaydory_ashenridgerail import cal
from rtm_repair_memodaydory_ebonyheathtern import a, b, c
from rtm_repair_memodaydory_firbanklark import unpack as mask_from
from rtm_repair_memodaydory_heatherbrooklark import d as route
from rtm_repair_memodaydory_heatherbrooklark import g, h, s, t
from rtm_repair_memodaydory_mistfordfinch import q
from rtm_repair_memodaydory_tidewindheron import storage

SEEDS = range(207101001, 207101005)
CPU = range(207133001, 207133004)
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


CLOCK = np.zeros(8, dtype=np.int64)


def fit_one(seed, k, trained):
    est = cal.select(cal.portfolio(seed, k), trained)["memory"]
    with patch.object(gate.base, "table", probe_model.w.c.isolated.first):
        theta = gate.train(seed, k, trained, est)
    return est.tolist(), theta


def tune(seed, trained, kind):
    return [fit_one(seed + 100 * k, k, trained) for k in range(8)], probes.learn(seed)


def compiled(arm, trained, params):
    items, state = params
    policy = probes.predict(state)
    return trained, [(np.asarray(est), theta, policy) for est, theta in items]


class Rebuild:
    def __init__(self, R, F, events):
        self.R, self.F = R, F
        self.events = events.ravel().copy()
        self.epoch = np.zeros_like(self.events)
        self.width = R.shape[-1]

    def revise(self, ids, rev, before, after):
        if (
            ids.ndim != 1
            or not len(ids)
            or any(
                arr.shape != ids.shape or arr.dtype.kind != "i"
                for arr in (ids, rev, before, after)
            )
            or np.any(ids < 0)
            or np.any(ids >= len(self.events))
            or np.unique(ids).size != len(ids)
            or np.any(after < 0)
            or np.any(after >= self.width)
        ):
            raise ValueError
        if not np.array_equal(self.epoch[ids], rev) or not np.array_equal(
            self.events[ids], before
        ):
            raise ValueError
        self.events[ids] = after
        self.epoch[ids] += 1

    def fit(self):
        return group.Compact.refit(self)


TRACE = np.zeros(4, dtype=np.int64)


def collect(seed, k, policy, arm):
    R0, F0, bad, clean, ids = recent.incident(seed, k)
    factory = {"dense": Rebuild, "replay": group.v.Archive}.get(arm, group.Compact)
    log = factory(R0, F0, bad)
    with patch.object(u, "circuit", nowgate.rel.circuit):
        prior, past = u.past(seed, k)
    R, F, M, law, ask, _ = nowgate.rel.circuit(seed, k)
    obs = u.collect(seed, R, ask)
    tags = nowgate.rel.joint.c.b.augment(M)
    levels = nowgate.rel.joint.paired(R, tags, obs)
    z = ranks.ranked(F, tags, prior, levels)[0]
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


def apply(arm, v, op, S, tables, wt, retain):
    pub = g.public(v)
    out = pub.copy()
    lock = np.zeros_like(retain) if arm == "gain" else retain.copy()
    full = np.ones(len(pub), bool)
    allrows = arm == "always"
    striped = arm in ("memory", "direct", "dense", "replay", "source", "gain")
    cap = 256 if striped else len(pub)
    for i in range(0, len(pub), cap):
        ix = slice(i, i + cap)
        part = route.e.subset(v, ix)
        saved = lock[ix]
        sub = wt[:, ix]
        tool = h.a.f.channels(part._replace(u=np.ones_like(part.u)), op)

        def opened(ix=ix, saved=saved):
            if allrows:
                return full[ix]
            return np.repeat(~saved.reshape(-1, 2).all(1), 2)

        def project(T, take, part=part, tool=tool, sub=sub):
            if take.all():
                return route.dot(part, tool, sub, T)
            return route.dot(route.e.subset(part, take), tool[:, take], sub[:, take], T)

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
    if arm == "gain":
        tt = now()
        out[retain] = pub[retain]
        lock |= retain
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


def exercise(job, trained, arm, check=False, reads=4):
    assert reads in (1, 2, 4)
    stamp = [now()]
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
    probe_time = now()
    log, change, P, F, signs, law2, records = collect(seed, k, policy, arm)
    history = log.fit()
    S, tables = views(P, F, signs, history)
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
    stampgate = now()
    pub = g.public(v)
    choices = policy(ctx[3], model[0], v.u)
    before, ids, actions, _ = nowgate.dispatch(v, op, weight, S, tables, req, choices)
    reply = probes.audit(ctx[3], ids, actions)
    update = v.u.copy()
    no, yes = [np.stack([arm0[j] for arm0 in choices])[actions, ids] for j in (1, 2)]
    update[ids] = np.where(reply, yes, no)
    v = v._replace(u=update)
    CLOCK[5] += now() - stampgate
    CLOCK[6] += int((actions == 0).sum())
    CLOCK[7] += int((actions == 1).sum())
    events.extend([int((actions == 0).sum()), int((actions == 1).sum())])
    live = route.e.subset(v, req)
    parent = np.zeros(len(live.u), bool)
    states = []
    error = 0.0
    cache = {}
    saved = np.array([], dtype=np.uint8)
    stamp.append(now())
    for j in range(reads):
        start = now()
        TRACE[0] += edit(log, change, j)
        if arm == "source" and j in cache:
            fit, out, locks = cache[j]
            TRACE[3] += 1
            CLOCK[0] += now() - start
        else:
            fit = log.fit() if j else history
            TRACE[1] += 1
            TRACE[2] += int(fit[0] != history[0])
            if j:
                S, tables = views(P, F, signs, fit)
            retain = mask_from(saved, len(parent)) if j else parent
            out = first.copy()
            locks = np.zeros(len(v.u), bool)
            CLOCK[0] += now() - start
            if req.any():
                out[req], locks[req] = apply(
                    arm, live, op, S, tables, weight[:, req], retain
                )
            start = now()
            if arm == "source":
                cache[j] = (fit, out, locks)
                if len(cache) > 2:
                    cache.pop(min(cache))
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
        held += saved.nbytes + sum(
            out.nbytes + lock.nbytes + np.asarray(fit[1]).nbytes
            for fit, out, lock in cache.values()
        )
        return (
            [(*z, target, ids, actions, reply, update) for z in states],
            error,
            [keep, held, moved],
        )
    hits = q.hits(states[0][0] == target)
    changed = (states[0][0] != states[-1][0]).reshape(-1, 2)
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
        job = new_job(seed, k, n)
        states, v, size = exercise(job, compiled(arm, *coef), arm, True)
        err = max(err, v)
        if arm == "memory":
            ref = states
        if arm in ARMS[1:]:
            for item, base in zip(states, ref):
                np.testing.assert_array_equal(item[0], base[0])
        if arm in ARMS[1:]:
            for nowstate, before in zip(states, ref):
                for pos in (0, 1, 3, 4, 5, 6, 7, 8, 9, 10):
                    np.testing.assert_array_equal(nowstate[pos], before[pos])
                err = max(err, float(abs(nowstate[2] - before[2]).max(initial=0.0)))
        assert err < 2e-12
        y = states[0][6]
        old, new = states[0][0], states[-1][0]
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
    jobs = [new_job(seed + 100 * k, k, n) for k in range(8)]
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
