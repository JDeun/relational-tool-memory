"""Account for learning, intervention and joint directional routing."""

import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_heatherbrooklark as fast
import rtm_repair_memodaydory_stonewoodswift as gate
from rtm_repair_memodaydory_ebonyheathtern import a, b, c
from rtm_repair_memodaydory_heatherbrooklark import d as route
from rtm_repair_memodaydory_heatherbrooklark import g, h, s, t
from rtm_repair_memodaydory_mistfordfinch import q
from rtm_repair_memodaydory_tidewindheron import explicit, storage

SEEDS = range(185501001, 185501005)
CPU = range(185533001, 185533004)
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


def tune(seed, trained, kind):
    return gate.fit(seed, trained)


def compiled(arm, trained, params):
    return trained, params


def table(seed, k):
    return route.graph(seed, k, (0.10, 0.50, 0.90, 1.0)[k // 2])


def exercise(job, trained, arm, check=False, reads=4):
    assert reads in (1, 2, 4) and (not check or reads == 4)
    stamp = [now()]
    trained, params = trained
    coef, model = trained
    R, law = table(job.seed, 2 * route.SIZES.index(job.size))
    state = s.start(job, trained)
    safe = fast.certificate(state[1], R)
    answer = np.where(safe, 3, gate.locate(job.seed, state, params))
    stamp.append(now())
    ctx, v, r = s.finish(job, trained, state, answer, arm == "always")
    w, act, reply, _x, _ = ctx
    stamp.append(now())
    op = model[2]
    if arm in ARMS[:2]:
        cache = fast.prepare(v, op, R, safe)
    elif arm == "replay":
        cache = h.project(v, op, R, True)
    elif arm in ("dense", "always"):
        cache = route.e.inputs(v, op)
    elif arm == "gain":
        keep = ~safe
        cache = (
            g.public(v),
            keep,
            route.prepare(route.e.subset(v, keep), op, R, True) if keep.any() else (),
        )
    else:
        cache = route.prepare(v, op, R, arm == "external")
    stamp.append(now())
    states = []
    error = 0.0
    if check:
        full = h.project(v, op, R, True)
    for flip in (False, True, False, True)[:reads]:
        context = t.edit(w) if flip else w
        weights = t.state(ctx, trained, context) if flip or arm == "always" else r
        mask = None
        if arm in (*ARMS[:2], "gain"):
            out, mask = fast.read(cache, weights, v, R)
        elif arm == "replay":
            out = g.vote(c.mix(cache, weights))
        elif arm in ("dense", "always"):
            out = g.vote(route.dot(v, cache, weights, R))
        else:
            out, mask = route.read(cache, weights, v, R)
        if not states:
            moved = 0 if mask is None else int((~mask).sum())
        current = context.z.old.sum(0)
        if check:
            alt = explicit(context, coef, "memory", np.minimum(act, 2), reply)
            error = max(error, float(abs(alt - np.asarray(weights)).max()))
            assert error < 2e-12
            np.testing.assert_array_equal(out, g.vote(c.mix(full, alt)))
        states.append(
            (out, current, None if not check else np.asarray(weights), act, reply)
        )
        stamp.append(now())
    for p, r0 in zip(states[:2], states[2:]):
        assert all(np.array_equal(q, z) for q, z in zip(p, r0))
    if check:
        return (
            states,
            error,
            [
                storage((w.z, w.d, act, reply, R)),
                storage(cache if isinstance(cache, tuple) else (cache,)),
                moved,
            ],
        )
    hits = q.hits(states[0][0] == h.target(job, job.seed, law))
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
                for pos in (0, 1, 3, 4):
                    np.testing.assert_array_equal(nowstate[pos], before[pos])
                err = max(err, float(abs(nowstate[2] - before[2]).max(initial=0.0)))
        assert err < 2e-12
        y = h.target(job, seed, table(seed, k)[1])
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
        if record["arm"] in ARMS[1:]:
            ref = next(
                t
                for t in rows
                if t["seed"] == record["seed"]
                and t["n"] == record["n"]
                and t["arm"] == "memory"
                and t["reads"] == record["reads"]
            )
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
