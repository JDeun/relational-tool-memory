"""Recheck normalized gates with separate trial and development streams."""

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
import rtm_repair_memodaydory_brightfirwren as shift
import rtm_repair_memodaydory_cedarfieldchat as gate
import rtm_repair_memodaydory_cloudhillauk as learned
import rtm_repair_memodaydory_duskharborjay as head_model
import rtm_repair_memodaydory_frostedelmgull as net
import rtm_repair_memodaydory_heatherbrooklark as fast
import rtm_repair_memodaydory_icewoodwren as dep
import rtm_repair_memodaydory_junehillchat as simulation
import rtm_repair_memodaydory_pineduskfinch as m
from rtm_repair_memodaydory_ashenridgerail import base as env
from rtm_repair_memodaydory_ashenridgerail import cal
from rtm_repair_memodaydory_duskharborjay import certificate, coarse, d, full
from rtm_repair_memodaydory_ebonyheathtern import a, b, c
from rtm_repair_memodaydory_heatherbrooklark import d as route
from rtm_repair_memodaydory_heatherbrooklark import g, h, s, t
from rtm_repair_memodaydory_mistfordfinch import q
from rtm_repair_memodaydory_tidewindheron import storage

SEEDS = range(198101001, 198101005)
CPU = range(198133001, 198133004)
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


def choose(state, v, S, wt, gain, bias, second, force):
    ids, support, tail = state[3:]
    lead, z, val, upper, miss = coarse.first(state, v, wt)
    row = np.arange(len(ids))
    other = 1 - lead
    alt = support[other, row]
    rem = tail[other, row]
    V = val[:, None, :] + miss[:, None, None] * alt
    cap = upper[:, None] + miss[:, None] * rem
    ans, done = certificate(ids, V, cap, gain, bias)
    if force:
        done[:] = False
    todo = ~done
    b = coarse.activate(state, other, todo) * miss[:, None]
    wide = todo.copy()
    if second and todo.any():
        actual = val[todo] + np.einsum("ij,ijk->ik", b[todo], alt[todo])
        outside = upper[todo] + (b[todo] * rem[todo]).sum(1)
        pred, ok = certificate(
            ids[todo], actual[:, None, :], outside[:, None], gain, bias
        )
        wide[todo] = ~ok
        ans[todo] = pred
    if wide.any():
        block = np.empty((2, len(ids), 5))
        block[lead, row] = z
        block[other, row] = b
        vv = d.e.subset(v, wide)
        scores = sum(
            (block[:, wide, j, None] * S[:, vv.labels[:, j]]).sum(0) for j in range(5)
        )
        scores[np.arange(len(vv.u)), g.public(vv)] += 1.0 - vv.u
        ans[wide] = full(scores, gain, bias)
    CLOCK[4] += len(ans) + int(todo.sum())
    return ans


def fit_one(seed, k, trained):
    with (
        patch.object(shift, "device", simulation.device),
        patch.object(gate.base, "table", simulation.c.isolated.first),
    ):
        return separated(seed, k, trained)


def separated(seed, k, trained):
    est = cal.select(cal.portfolio(seed, k), trained)["memory"]
    params = shift.fit(seed, k)
    return (
        est.tolist(),
        gate.train(seed, k, trained, est),
        np.asarray(params).tolist(),
        head_model.fit(seed, k, params).tolist(),
    )


def tune(seed, trained, kind):
    mass, nets = net.fit(seed, trained[1][2], factor=True)
    return [
        mass.tolist(),
        [[x.tolist() for x in part] for part in nets],
        [fit_one(seed + 100 * k, k, trained) for k in range(8)],
    ]


def compiled(arm, trained, params):
    mass, nets, policies = params
    block = np.asarray(mass), tuple(tuple(np.asarray(x) for x in part) for part in nets)
    return trained, policies, block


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


def bank(arm, v, op, R, block):
    if arm == "initial":
        return fast.prepare(v, op, R, fast.certificate(v.u, R))
    if arm in ARMS[:4]:
        return coarse.prepare(v, R, block)
    if arm == "external":
        return h.project(v, op, R)
    if arm == "always":
        return route.e.inputs(v, op)
    data = (
        learned.tools(net.setup(v, block)) if arm == "source" else route.e.inputs(v, op)
    )
    return learned.cache(v, data, R, True)


def read(arm, v, R, cache, weights, head=None):
    if arm == "initial":
        return fast.read(cache, weights, v, R)[0]
    if arm in ARMS[:4]:
        return choose(cache, v, R, weights, *head, arm != "replay", arm == "dense")
    if arm == "external":
        return full(c.mix(cache, weights), *head)
    if arm == "always":
        return full(route.dot(v, cache, weights, R), *head)
    ids, slots, mass, missing, tools = cache
    den = c.mix(mass[:, :, None], weights)
    prob = c.mix(slots, weights) / den
    tail = c.mix(missing[:, :, None], weights) / den
    ans, ok = certificate(ids, prob[:, None, :], tail, *head)
    if not ok.all():
        ix = ~ok
        out = route.dot(route.e.subset(v, ix), tools[:, ix], weights[:, ix], R)
        ans[ix] = full(out, *head)
    return ans


def refresh(arm, v, R, cache, weights, mask, head=None):
    if arm == "initial":
        pub, keep, bank0 = cache
        short = (
            pub[mask],
            keep[mask],
            dep.part(bank0, mask[keep]) if keep[mask].any() else (),
        )
    elif arm in ARMS[:4]:
        x, nets, den, ids, support, tail = cache
        short = x[mask], nets, den[:, mask], ids[mask], support[:, mask], tail[:, mask]
    elif arm in ("external", "always"):
        short = cache[:, mask]
    else:
        short = dep.part(cache, mask)
    return read(arm, route.e.subset(v, mask), R, short, weights[:, mask], head)


def exercise(job, trained, arm, check=False, reads=4):
    assert reads in (1, 2, 4) and (not check or reads == 4)
    stamp = [now()]
    trained, params, block = trained
    coef, model = trained
    op = model[2]
    seed = job.seed
    k = seed % 1000 // 100
    est, theta, params0, beta = params[k]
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
    one = bank("initial", v, op, R, block)
    first = read("initial", v, R, one, r)
    stamp.append(now())
    req = dp.chance(seed, len(u) // 2)
    raw, flags, law2, _ = simulation.device(seed, k)
    S = shift.predict(raw, flags, np.asarray(params0))
    drift = head_model.contrast(raw, S)
    head = 1.0 + beta[0] * drift, beta[1] * drift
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
    vv = route.e.subset(v, req)
    two = bank(arm, vv, op, S, block) if req.any() else ()
    stamp.append(now())
    states = []
    error = 0.0
    versions = []
    for j, flip in enumerate((False, True, False, True)[:reads]):
        if j == 1:
            mark = dep.edit(seed, len(u), 1 if k % 2 == 0 else len(u) // 32)
        context = dep.perturb(w, mark) if flip else w
        if j >= 2:
            # Only old varies inside this transaction. Other dependencies are immutable.
            pos = j - 2
            assert np.array_equal(versions[pos], context.z.old)
            out, _, pair, _, _, base = states[pos]
            out, base = out.copy(), base.copy()
            pre, post = pair.copy()
        elif j:
            mask = dep.pairs(mark)
            prev = states[0]
            pre, post = prev[2].copy()
            sub = dep.restrict(context, mark)
            pre[:, mark] = learned.weights(sub, coef, early[mark], ctx[2][mark])
            post[:, mark] = learned.weights(sub, coef2[:, :, mark], ix[mark], y[mark])
            base = first.copy()
            base[mask] = refresh("initial", v, R, one, pre, mask)
            out = prev[0].copy()
            out[mask & ~req] = base[mask & ~req]
            if (req & mask).any():
                out[req & mask] = refresh(
                    arm, vv, S, two, post[:, req], mask[req], head
                )
        else:
            pre = t.state(ctx, trained, context) if flip else r
            base = read("initial", v, R, one, pre) if j else first
            post = np.asarray(c.weights(s.a.h.channel(context, coef2, "memory"), ix, y))
            out = base.copy()
            if req.any():
                out[req] = read(arm, vv, S, two, post[:, req], head)
        if j < 2:
            versions.append(context.z.old.copy())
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
                np.testing.assert_array_equal(
                    out[req],
                    full(c.mix(h.project(vv, op, S, True), alt[:, req]), *head),
                )
        states.append((out, context.z.old.sum(0), np.stack([pre, post]), act, y, base))
        stamp.append(now())
    for left, right in zip(states[:2], states[2:]):
        assert all(np.array_equal(p, q0) for p, q0 in zip(left, right))
    target = np.where(req, h.target(job, seed + 12000, law2), h.target(job, seed, law))
    moved = int(safe.sum())
    if check:
        if req.any() and arm in ARMS[:4]:
            two = (two[0], *two[2:])
        keep = storage((w.z, w.d, early, ctx[2], R, S, req, act, y, coef2, head))
        return (
            [(*z, target) for z in states],
            error,
            [keep, storage((one, two, tuple(versions), tuple(states))), moved],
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
