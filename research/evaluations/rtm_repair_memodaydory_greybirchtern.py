"""Recheck sparse certificate with separate trial and development streams."""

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
import rtm_repair_memodaydory_clearpinepipit as fine
import rtm_repair_memodaydory_cloudhillauk as learned
import rtm_repair_memodaydory_frostedelmgull as net
import rtm_repair_memodaydory_hazelbaydove as coarse
import rtm_repair_memodaydory_heatherbrooklark as fast
import rtm_repair_memodaydory_junehillchat as simulation
import rtm_repair_memodaydory_pineduskfinch as m
from rtm_repair_memodaydory_ashenridgerail import base as env
from rtm_repair_memodaydory_ashenridgerail import cal
from rtm_repair_memodaydory_ebonyheathtern import a, b, c
from rtm_repair_memodaydory_heatherbrooklark import d as route
from rtm_repair_memodaydory_heatherbrooklark import g, h, s, t
from rtm_repair_memodaydory_mistfordfinch import q
from rtm_repair_memodaydory_tidewindheron import storage

SEEDS = range(197501001, 197501005)
CPU = range(197533001, 197533004)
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


def forward(state, v, S, wt, force=False, loose=False):
    start = now()
    x, _nets, _den, ids, support, tail = state
    lead, z, val, upper, miss = coarse.first(state, v, wt)
    CLOCK[1] += now() - start
    start = now()
    r = np.arange(len(x))
    other = 1 - lead
    alt = support[other, r]
    rem = tail[other, r]
    certify = coarse.certify if loose else fine.certify
    ans, done = certify(ids, val, upper, alt, rem, miss, S.shape[-1])
    CLOCK[2] += now() - start
    start = now()
    if force:
        done[:] = False
    todo = ~done
    b = coarse.activate(state, other, todo) * miss[:, None]
    if todo.any():
        val[todo] += np.einsum("ij,ijk->ik", b[todo], alt[todo])
        upper[todo] += (b[todo] * rem[todo]).sum(1)
        ans[todo] = m.a.g.winner(ids[todo], val[todo])
    wide = todo & ~coarse.pair(val.max(1) - upper > (S.shape[-1] + 1) * 2.0e-12)
    if wide.any():
        block = np.empty((2, len(x), 5))
        block[lead, r] = z
        block[other, r] = b
        vv = route.e.subset(v, wide)
        scores = sum(
            (block[:, wide, j, None] * S[:, vv.labels[:, j]]).sum(0) for j in range(5)
        )
        scores[np.arange(len(vv.u)), g.public(vv)] += 1.0 - vv.u
        ans[wide] = g.vote(scores)
    CLOCK[3] += now() - start
    CLOCK[4] += len(x) + int(todo.sum())
    return ans


def fit_one(seed, k, trained):
    with (
        patch.object(shift, "device", simulation.device),
        patch.object(gate.base, "table", simulation.c.isolated.first),
    ):
        return separated(seed, k, trained)


def separated(seed, k, trained):
    est = cal.select(cal.portfolio(seed, k), trained)["memory"]
    return (
        est.tolist(),
        gate.train(seed, k, trained, est),
        np.asarray(shift.fit(seed, k)).tolist(),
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
    safe = fast.certificate(v.u, R)
    if arm in ARMS[:4]:
        start = now()
        out = coarse.prepare(v, R, block)
        CLOCK[0] += now() - start
        return out
    if arm == "gain":
        return fast.prepare(v, op, R, safe)
    if arm == "always":
        return route.prepare(v, op, R)
    if arm == "external":
        return learned.cache(v, learned.tools(net.setup(v, block)), R)
    public = g.public(v)
    keep = ~safe
    if safe.all():
        return public, keep, ()
    sub = route.e.subset(v, keep)
    return public, keep, learned.cache(sub, learned.tools(net.setup(sub, block)), R)


def read(arm, v, R, cache, weights):
    if arm in ARMS[:4]:
        return forward(
            cache, v, R, weights, force=arm == "dense", loose=arm == "replay"
        )
    if arm in ("gain", "source"):
        return fast.read(cache, weights, v, R)[0]
    return route.read(cache, weights, v, R)[0]


def exercise(job, trained, arm, check=False, reads=4):
    assert reads in (1, 2, 4) and (not check or reads == 4)
    stamp = [now()]
    trained, params, block = trained
    coef, model = trained
    op = model[2]
    seed = job.seed
    k = seed % 1000 // 100
    est, theta, params0 = params[k]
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
    one = bank(arm, v, op, R, block)
    first = read(arm, v, R, one, r)
    stamp.append(now())
    req = dp.chance(seed, len(u) // 2)
    raw, flags, law2, _ = simulation.device(seed, k)
    S = shift.predict(raw, flags, np.asarray(params0))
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
    for j, flip in enumerate((False, True, False, True)[:reads]):
        context = t.edit(w) if flip else w
        pre = t.state(ctx, trained, context) if flip else r
        base = read(arm, v, R, one, pre) if j else first
        post = np.asarray(c.weights(s.a.h.channel(context, coef2, "memory"), ix, y))
        out = base.copy()
        if req.any():
            out[req] = read(arm, vv, S, two, post[:, req])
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
                    out[req], g.vote(c.mix(h.project(vv, op, S, True), alt[:, req]))
                )
        states.append((out, context.z.old.sum(0), np.stack([pre, post]), act, y, base))
        stamp.append(now())
    for left, right in zip(states[:2], states[2:]):
        assert all(np.array_equal(p, q0) for p, q0 in zip(left, right))
    target = np.where(req, h.target(job, seed + 12000, law2), h.target(job, seed, law))
    moved = int(safe.sum())
    if check:
        if arm in ARMS[:4]:
            one = (one[0], *one[2:])
            if req.any():
                two = (two[0], *two[2:])
        keep = storage((w.z, w.d, early, ctx[2], R, S, req, act, y, coef2))
        return [(*z, target) for z in states], error, [keep, storage((one, two)), moved]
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
