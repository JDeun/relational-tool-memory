"""Time an edit-safe conditional layer and the matching direct implementation."""

import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_alderharborjay as g
import rtm_repair_memodaydory_meadowcreekwren as cal
import rtm_repair_memodaydory_silverbayheron as route
from rtm_repair_memodaydory_alderharborjay import f
from rtm_repair_memodaydory_ebonyheathtern import a, b, c, e
from rtm_repair_memodaydory_mistfordfinch import q
from rtm_repair_memodaydory_silverbayheron import d, t
from rtm_repair_memodaydory_tidewindheron import channel, explicit, storage

SEEDS = range(181701001, 181701005)
CPU = range(181733001, 181733004)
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
    return "learned" if arm in ARMS[:3] else "standard"


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def tune(seed, trained, kind):
    z = t.fit(seed, trained)[1]
    return [
        z,
        [arr.tolist() for arr in route.train(seed, trained, z)]
        if kind == "learned"
        else None,
    ]


def compiled(arm, trained, params):
    z, network = params
    net = None if network is None else tuple(np.asarray(v) for v in network)
    return trained, z, net


def decide(arm, w, u, log, model, coef, z, net):
    if arm in ARMS[:3]:
        q, skip, lookup, _ = route.plan(w, u, log, model, coef, z, net)
        return q, skip, lookup
    if arm == "replay":
        return route.e.plan(w, u, log, model, coef, z)
    rule = {
        "always": d.selector,
        "source": t.full,
        "external": route.c.gate(z),
        "gain": t.gate(z),
    }[arm]
    return rule(w, u, log, model, coef), None, None


def exercise(job, trained, arm, check=False, reads=4):
    assert reads in (1, 2, 4) and (not check or reads == 4)
    stamp = [now()]
    (coef, model), z, net = trained
    w = job.observe()
    stamp.append(now())
    u = e.types(job._episode, model[0])
    choose = 1 - 2 * u <= 2 * job.size * b.d.TOL
    session = job._episode
    loc, skip, table = decide(
        arm, w, u, (session.inv, session.log, job.size), model, coef, z, net
    )
    act = np.where(choose, loc, 3)
    reply = job.ask(act)
    x = job.reveal()
    index = np.minimum(2, act)
    stamp.append(now())
    raw = f.view(x, model, u)
    sparse = arm in ("memory", "direct", "replay")
    if sparse:
        cache = route.prepare(raw, x.x.mode, model, z, skip, table)
    else:
        view = cal.i.adjust(raw, z)
        parts = f.channels(view, model[2])
        cache = (view, parts)
    moved = int(skip.sum()) if sparse else 0
    total = w.z.old.sum(0)
    amended = total - 2 * w.z.old[2] if reads > 1 else None
    stamp.append(now())
    states = []
    error = 0.0
    if check:
        full = e.channels(x, model, 1)
    for flip in (False, True, False, True)[:reads]:
        current = amended if flip else total
        old = w.z.old
        if flip:
            old = old.copy()
            old[2] *= -1
        context = w._replace(z=w.z._replace(old=old))
        weights = None
        if sparse:
            out = route.read(cache, context, act, reply, coef)
        if not sparse or check:
            weights = c.weights(channel(context, coef, "memory"), index, reply)
            if not sparse:
                out = f.vote(view.labels, c.mix(parts, weights))
        if check:
            np.testing.assert_array_equal(context.z.old.sum(0), current)
            alt = explicit(context, coef, "memory", index, reply)
            error = max(error, float(abs(alt - np.asarray(weights)).max()))
            assert error < 2e-12
            names = np.broadcast_to(np.arange(x.size), full[0].shape)
            np.testing.assert_array_equal(
                out,
                g.winner(names, cal.i.q.norm(c.mix(full, alt), u, e.g.general(x.x), z)),
            )
        states.append(
            (out, current, None if not check else np.asarray(weights), act, reply)
        )
        stamp.append(now())
    for p, r in zip(states[:2], states[2:]):
        assert all(np.array_equal(q, z) for q, z in zip(p, r))
    if check:
        shared = (
            total,
            amended,
            w.z,
            w.d,
            act,
            reply,
            x.task.flag,
            x.task.ans,
            x.typ,
            x.log,
            x.order,
            x.inv,
            x.x.left,
            x.x.right,
            x.x.mode,
        )
        return states, error, [storage(shared), storage(cache), moved]
    hits = q.hits(states[0][0] == x.task.target(x.w))
    changed = (states[0][0] != states[int(reads > 1)][0]).reshape(-1, 2)
    stamp.append(now())
    return [
        np.diff(stamp).tolist()[:-1] + [0] * (4 - reads) + [stamp[-1] - stamp[-2]],
        hits,
        int(changed.sum()),
        int(changed.any(1).sum()),
        int((act < 3).sum()),
        moved,
    ]


def trial(seed, k, coef, n=512):
    data = {}
    err = 0.0
    for arm in ARMS:
        job = t.job(seed, k, n)
        states, v, size = exercise(job, compiled(arm, *coef), arm, True)
        err = max(err, v)
        if arm == "memory":
            ref = states
        if arm in ARMS[1:7]:
            for item, base in zip(states, ref):
                np.testing.assert_array_equal(item[0], base[0])
        if arm in ARMS[1:3]:
            for nowstate, before in zip(states, ref):
                for pos in (0, 1, 3, 4):
                    np.testing.assert_array_equal(nowstate[pos], before[pos])
                err = max(err, float(abs(nowstate[2] - before[2]).max(initial=0.0)))
        assert err < 2e-12
        y = job._episode.task.target(job._episode.w)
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
    jobs = [t.job(seed + 100 * k, k, n) for k in range(8)]
    loaded = now()
    coef = (
        np.asarray(coeff),
        (b.c.Model(rate, np.asarray(table)), unpack(base), unpack(op)),
    )
    coef = compiled(arm, coef, params)
    prepared = now()
    warm = peak()
    rows = [exercise(job, coef, arm, reads=reads) for job in jobs]
    end = now()
    return {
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
        if record["arm"] in ARMS[1:7]:
            ref = next(
                t
                for t in rows
                if t["seed"] == record["seed"]
                and t["n"] == record["n"]
                and t["arm"] == "memory"
                and t["reads"] == record["reads"]
            )
            length = (
                6 if record["arm"] == "direct" else 5 if record["arm"] == "dense" else 4
            )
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
