"""Compare active selection through correction and restoration."""

import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_alderharborjay as g
import rtm_repair_memodaydory_brookridgehawk as bound
import rtm_repair_memodaydory_meadowcreekwren as cal
import rtm_repair_memodaydory_sandbarfinch as m
from rtm_repair_memodaydory_alderharborjay import f
from rtm_repair_memodaydory_ebonyheathtern import a, b, c, e
from rtm_repair_memodaydory_mistfordfinch import q
from rtm_repair_memodaydory_tidewindheron import channel, explicit, storage

SEEDS = range(179901001, 179901005)
CPU = range(179933001, 179933004)
ARMS = (
    "memory",
    "direct",
    "dense",
    "replay",
    "external",
    "version",
    "source",
    "random",
)


def name(arm):
    return "shared"


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def dense(kind):
    def run(w, u, log, model, coef):
        probs = (
            cal.j.source(log, model[1])
            if kind == "source"
            else [np.full(len(u), 0.5)] * 2
        )
        weights = np.asarray(list(cal.j.v.branches(channel(w, coef, "memory"))))
        score = np.zeros((3, len(u)))
        for mode, p in enumerate(probs):
            for delta in range(-2, 3):
                v = f.View(
                    None,
                    np.full(len(u), delta),
                    np.full(len(u), 2 + mode * delta),
                    p,
                    u,
                )
                aa, bb = f.channels(v, model[2])
                mass = weights[:, 0, :, :, None] * aa + weights[:, 1, :, :, None] * bb
                score += 0.25 * mass.max(3).sum(0)
        return m.b.pick(score)

    return run


def tune(seed, trained):
    rules = {
        "random": "random",
        "version": cal.j.v.selector,
        "source": dense("source"),
        "memory": m.policy(m.compile_table(trained[1][2])),
    }
    return cal.train(seed, trained, 256, rules)[1]


def compiled(arm, trained, params):
    op = trained[1][2]
    z = params[arm if arm in ARMS[5:] else "memory"][0]
    if arm == "external":
        curves = m.b.compile_table(op)

        def rule(w, u, log, model, coef):
            return m.b.pick(m.b.score(channel(w, coef, "memory"), u, curves))
    elif arm in ("source", "dense"):
        rule = dense(arm)
    elif arm == "version":
        rule = cal.j.v.selector
    elif arm == "random":
        rule = None
    else:
        rule = m.policy(m.compile_table(op))
    return trained, z, rule


def certificate(v, parts, r, p, w, idx, scale):
    lo, hi = bound.certify(v, parts, r, p, scale)
    return lo | hi


def exercise(job, trained, arm, check=False, reads=4):
    assert reads in (1, 2, 4) and (not check or reads == 4)
    stamp = [now()]
    (coef, model), z, rule = trained
    w = job.observe()
    stamp.append(now())
    u = e.types(job._episode, model[0])
    choose = 1 - 2 * u <= 2 * job.size * b.d.TOL
    session = job._episode
    loc = (
        e.h.choose(job.seed, job.n)
        if rule is None
        else rule(w, u, (session.inv, session.log, job.size), model, coef)
    )
    act = np.where(choose, loc, 3)
    reply = job.ask(act)
    x = job.reveal()
    index = np.minimum(2, act)
    stamp.append(now())
    view = cal.i.adjust(f.view(x, model, u), z)
    parts = f.channels(view, model[2])
    cache = (view, parts)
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
        if arm == "replay":
            ind = c.weights(channel(context, coef, "independent"), index, reply)
            out, _skip, _ = bound.e.selective(
                view, parts, ind, context, index, reply, coef, certificate
            )
        if arm != "replay" or check:
            weights = c.weights(channel(context, coef, "memory"), index, reply)
            if arm != "replay":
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
        moved = 0
        return states, error, [storage(shared), storage(cache), moved]
    hits = q.hits(states[0][0] == x.task.target(x.w))
    changed = (states[0][0] != states[int(reads > 1)][0]).reshape(-1, 2)
    stamp.append(now())
    return [
        np.diff(stamp).tolist()[:-1] + [0] * (4 - reads) + [stamp[-1] - stamp[-2]],
        hits,
        int(changed.sum()),
        int(changed.any(1).sum()),
    ]


def trial(seed, k, coef, n=512):
    data = {}
    err = 0.0
    for arm in ARMS:
        job = g.job(seed, k, n)
        states, v, size = exercise(job, compiled(arm, *coef), arm, True)
        err = max(err, v)
        if arm == "memory":
            ref = states
        if arm in ARMS[1:5]:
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
    params = tune(seed, coef)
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
        tune(seed, (coef, (typ, base, op))),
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
    jobs = [g.job(seed + 100 * k, k, n) for k in range(8)]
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
        for parts, (hit_x, hit_y, both), count, k in record["rows"]:
            assert (
                len(parts) == 8
                and parts[3 + record["reads"] : 7] == [0] * (4 - record["reads"])
                and min(parts) >= 0
                and 0 <= both <= min(hit_x, hit_y) <= record["n"]
            )
            assert (
                max(hit_x, hit_y) <= record["n"] and hit_x + hit_y - both <= record["n"]
            )
            assert 0 <= count <= 2 * record["n"] and 0 <= k <= record["n"]
        if record["arm"] in ARMS[1:5]:
            ref = next(
                t
                for t in rows
                if t["seed"] == record["seed"]
                and t["n"] == record["n"]
                and t["arm"] == "memory"
                and t["reads"] == record["reads"]
            )
            assert [z[1:] for z in ref["rows"]] == [z[1:] for z in record["rows"]]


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
