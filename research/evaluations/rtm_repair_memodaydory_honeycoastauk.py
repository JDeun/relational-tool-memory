"""Charge validity checks, state copies and sparse refreshes on both time horizons."""

import json
import resource
import subprocess
import sys
from copy import copy
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_ashenridgerail as dp
import rtm_repair_memodaydory_cedarfieldchat as gate
import rtm_repair_memodaydory_cloudhillauk as learned
import rtm_repair_memodaydory_frostedelmgull as net
import rtm_repair_memodaydory_heatherbrooklark as fast
import rtm_repair_memodaydory_icewoodwren as dep
from rtm_repair_memodaydory_ashenridgerail import base as env
from rtm_repair_memodaydory_ashenridgerail import cal
from rtm_repair_memodaydory_ebonyheathtern import a, b, c
from rtm_repair_memodaydory_heatherbrooklark import d as route
from rtm_repair_memodaydory_heatherbrooklark import g, h, s, t
from rtm_repair_memodaydory_mistfordfinch import q
from rtm_repair_memodaydory_tidewindheron import storage

SEEDS = range(193501001, 193501005)
CPU = range(193533001, 193533004)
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


def forward(cache, v, S, wt, dense=False, force=False):
    x, nets, denom = cache
    n = len(x)
    rows = np.arange(n)
    wt = np.asarray(wt)
    mass = denom * wt
    total = mass.sum(0)
    first = mass.argmax(0)

    def branch(j, idx):
        gate, up, down = nets[j]
        start = now()
        inp = x[idx]
        CLOCK[0] += now() - start
        start = now()
        h = np.maximum(net.activate(inp, gate, up) @ down, 0.0)
        CLOCK[1] += now() - start
        start = now()
        norm = h.sum(1)
        h[norm == 0] = 1.0
        h *= (denom[j, idx] / h.sum(1))[:, None]
        proj = sum(h[:, k, None] * S[j, v.labels[idx, k]] for k in range(5))
        ans = proj * v.u[idx, None]
        CLOCK[2] += now() - start
        CLOCK[4] += len(idx)
        return ans

    if dense:
        out = np.stack([branch(j, rows) for j in (0, 1)])
        out[:, rows, g.public(v)] += denom * (1 - v.u)
        return out
    start = now()
    out = np.zeros((n, S.shape[2]))
    out[rows, g.public(v)] = total * (1 - v.u)
    CLOCK[3] += now() - start

    def add(j, mask):
        start = now()
        ix = rows[mask]
        CLOCK[0] += now() - start
        if len(ix):
            out[ix] += wt[j, ix, None] * branch(j, ix)

    for j in range(2):
        add(j, first == j)
    top = np.partition(out, -2, axis=1)[:, -2:]
    spare = mass[1 - first, rows] * v.u * S.max()
    good = top[:, 1] - top[:, 0] > spare + (S.shape[2] + 1) * 1.0e-12 * total
    done = np.repeat(good.reshape(-1, 2).all(1), 2)
    if force:
        done[:] = False
    for j in range(2):
        add(j, (first != j) & ~done)
    return g.vote(out)


def fit_one(seed, k, trained):
    est = cal.select(cal.portfolio(seed, k), trained)["memory"]
    return est.tolist(), gate.train(seed, k, trained, est)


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
    if arm in (*ARMS[:3], "always"):
        return net.setup(v, block)
    if arm == "gain":
        return fast.prepare(v, op, R, safe)
    if arm == "replay":
        return forward(net.setup(v, block), v, R, np.ones((2, len(v.u))), True)
    if arm == "external":
        return learned.cache(v, learned.tools(net.setup(v, block)), R)
    public = g.public(v)
    keep = ~safe
    if safe.all():
        return public, keep, ()
    sub = route.e.subset(v, keep)
    return public, keep, learned.cache(sub, learned.tools(net.setup(sub, block)), R)


def read(arm, v, R, cache, weights):
    if arm in ARMS[:3]:
        return forward(cache, v, R, weights, force=arm == "dense")
    if arm == "always":
        return g.vote(c.mix(forward(cache, v, R, weights, True), weights))
    if arm in ("gain", "source"):
        return fast.read(cache, weights, v, R)[0]
    if arm == "replay":
        return g.vote(c.mix(cache, weights))
    return route.read(cache, weights, v, R)[0]


def refresh(arm, v, R, cache, weights, mask):
    if arm == "memory":
        x, nets, den = cache
        short = x[mask], nets, den[:, mask]
    elif arm == "replay":
        short = cache[:, mask]
    elif arm == "external":
        short = dep.part(cache, mask)
    else:
        pub, keep, bank0 = cache
        short = (
            pub[mask],
            keep[mask],
            dep.part(bank0, mask[keep]) if keep[mask].any() else (),
        )
    return read(arm, route.e.subset(v, mask), R, short, weights[:, mask])


def exercise(job, trained, arm, check=False, reads=4):
    assert reads in (1, 2, 4) and (not check or reads == 4)
    stamp = [now()]
    sparse = arm not in ("dense", "source")
    arm = (
        "source",
        "source",
        "source",
        "memory",
        "external",
        "replay",
        "gain",
        "gain",
    )[ARMS.index(arm)]
    trained, params, block = trained
    coef, model = trained
    op = model[2]
    seed = job.seed
    k = seed % 1000 // 100
    est, theta = params[k]
    est = np.asarray(est)
    fee, fail = learned.prices(seed, job.n // 2)
    R, law = learned.table(seed, k)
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
    S, law2 = route.graph(seed + 12000, k, 0.18)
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
        elif j and sparse:
            mask = dep.pairs(mark)
            prev = states[0]
            pre, post = prev[2].copy()
            sub = dep.restrict(context, mark)
            pre[:, mark] = learned.weights(sub, coef, early[mark], ctx[2][mark])
            post[:, mark] = learned.weights(sub, coef2[:, :, mark], ix[mark], y[mark])
            base = first.copy()
            base[mask] = refresh(arm, v, R, one, pre, mask)
            out = prev[0].copy()
            out[mask & ~req] = base[mask & ~req]
            if (req & mask).any():
                out[req & mask] = refresh(arm, vv, S, two, post[:, req], mask[req])
        else:
            pre = t.state(ctx, trained, context) if flip else r
            base = read(arm, v, R, one, pre) if j else first
            post = np.asarray(c.weights(s.a.h.channel(context, coef2, "memory"), ix, y))
            out = base.copy()
            if req.any():
                out[req] = read(arm, vv, S, two, post[:, req])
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
                    out[req], g.vote(c.mix(h.project(vv, op, S, True), alt[:, req]))
                )
        states.append((out, context.z.old.sum(0), np.stack([pre, post]), act, y, base))
        stamp.append(now())
    for left, right in zip(states[:2], states[2:]):
        assert all(np.array_equal(p, q0) for p, q0 in zip(left, right))
    target = np.where(req, h.target(job, seed + 12000, law2), h.target(job, seed, law))
    moved = int(safe.sum())
    if check:
        if arm in (*ARMS[:3], "always"):
            one = (one[0], one[2])
            if req.any():
                two = (two[0], two[2])
        keep = storage((w.z, w.d, early, ctx[2], R, S, req, act, y, coef2))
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
    coef = c.fit(seed)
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
    coef, (typ, base, op) = c.fit(seed)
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
