"""Reversible source and type edits with a two-channel hidden state."""

import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_seafieldlark as f
from rtm_repair_memodaydory_mistfordfinch import a, c, d, e, q
from rtm_repair_memodaydory_mistfordfinch import r as learn
from rtm_repair_memodaydory_seafieldlark import b

SEEDS = range(163501001, 163501005)
CPU = range(163541001, 163541004)
ARMS = ("memory", "direct", "dense", "replay", "residual", "unlink", "output", "remove")


def name(arm):
    return "common"


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def train(seed):
    model = b.fit(seed)
    return (
        *model,
        [
            learn.fit(seed + 100 * k, *f.config(k), model[2].kernel)["memory"]
            for k in a.CASES
        ],
    )


def job(seed, k, n):
    return b.Episode(seed, n, *f.config(k))


def prepare(model):
    typ, base, m, priors = model
    return [
        (typ, base, e.kernel(base, n), m.kernel, e.kernel(m, n), pi)
        for (n, _), pi in zip(map(f.config, a.CASES), priors)
    ]


def cut(x, part):
    return type(x)(*(v[part] for v in x))


def accum(m, typ, log):
    _, base, mat, *_ = m
    return a.evidence(typ).sum(0), d.stats(log, e.evidence(base, mat, log))


def run(t, m, arm, x, vals, arr):
    kind, base, _, K, _, pi = m
    delta, stat = arr
    p = d.prob(base, x, stat)
    cp = 1 / (1 + np.exp(-delta * np.log(kind.rate / (1 - kind.rate))))
    u = c.u(t.task, kind, cp)
    rows = b.channels(t.x, t.inv, K, vals, p if arm != "remove" else p * 0 + 0.5, u)
    if arm in ("memory", "direct"):
        y = f.sparse(rows, pi, arm == "memory")[0]
    elif arm == "residual":
        y = f.residual(rows, pi)
    elif arm == "output":
        y = f.output(rows, pi)
    elif arm == "unlink":
        y = b.answer(b.direct(rows, b.independent(pi)))
    else:
        y = b.answer(b.direct(rows, pi))
    return y, p, cp, u, rows


def exercise(t, m, arm, check=False):
    stamps = [now()]
    t.observe()
    typ, log = t.typ, b.align(t.inv, t.log)
    stamps.append(now())
    rest = (
        None
        if arm == "replay"
        else accum(m, cut(typ, slice(1, None)), cut(log, slice(1, None)))
    )
    stamps.append(now())
    x = b.coordinates(t.inv, t.x)
    vals = d.rows(m[4], x)
    stamps.append(now())
    states = []
    traces = []
    for step in range(4):
        if step:
            typ, log = a.edit(typ), q.edit(log)
        if rest is None:
            arr = accum(m, typ, log)
        else:
            first = accum(m, cut(typ, slice(1)), cut(log, slice(1)))
            arr = tuple(left + right for left, right in zip(rest, first))
        states.append((*run(t, m, arm, x, vals, arr), *arr))
        traces.append((typ, log))
        stamps.append(now())
    for z, y in zip(states[:2], states[2:]):
        for v, w in zip(z, y):
            assert np.array_equal(v, w)
    for z, y in zip(traces[:2], traces[2:]):
        for u1, u2 in zip(z, y):
            for l, r in zip(u1, u2):
                assert np.array_equal(l, r)
    if check:
        kind, base, prior, K, mat, pi = m
        err = 0.0
        for (ty, lg), (ans, p, cp, u, z, delta, stat) in zip(traces, states):
            pr = e.belief(base, prior, x, lg)
            pc = c.posterior(kind.rate, ty)
            post = c.u(t.task, kind, pc)
            ref = b.channels(
                t.x,
                t.inv,
                K,
                d.rows(mat, x),
                pr if arm != "remove" else pr * 0 + 0.5,
                post,
            )
            err = max(
                err,
                *(
                    float(abs(l - r).max())
                    for l, r in ((post, u), (pr, p), (pc, cp), (ref, z))
                ),
            )
            if arm in ARMS[:5]:
                np.testing.assert_array_equal(ans, b.answer(b.expand(ref, pi)))
        assert err < 2.0e-12
        return states, err
    y = t.task.target(t.w)
    orig = states[0][0]
    hits = q.hits(orig == y)
    changed = (orig != states[1][0]).reshape(-1, 2)
    stamps.append(now())
    return [
        list(np.diff(stamps).tolist()),
        hits,
        int(changed.sum()),
        int(changed.any(1).sum()),
    ]


def trial(seed, k, maps, n=512):
    data = {}
    err = 0.0
    for arm in ARMS:
        t = job(seed, k, n)
        states, v = exercise(t, maps[k], arm, True)
        err = max(err, v)
        if arm == "memory":
            ref = states
        if arm in ARMS[1:5]:
            for i, j in zip(states, ref):
                np.testing.assert_array_equal(i[0], j[0])
        y = t.task.target(t.w)
        a0, b0 = states[0][0], states[1][0]
        data[arm] = [
            int((a0 != b0).sum()),
            int((a0 != b0).reshape(-1, 2).any(1).sum()),
            q.score(y, a0, b0),
            q.hits(a0 == y),
        ]
    return [data, err]


def batch(seed):
    maps = prepare(train(seed))
    return [trial(seed + 100 * k, k, maps) for k in a.CASES]


def study(seeds):
    return [batch(s) for s in seeds]


def pack(m):
    return [m.low, m.high, m.kernel.tolist()]


def unpack(m):
    return e.Fit(m[0], m[1], np.asarray(m[2]))


def fit_cost(seed, kind):
    before = peak()
    start = now()
    typ, base, m, priors = train(seed)
    return {
        "before": before,
        "fit": now() - start,
        "peak": peak(),
        "parameters": [
            typ.rate,
            typ.table.tolist(),
            pack(base),
            pack(m),
            np.array(priors).tolist(),
        ],
    }


def worker(seed, n, arm):
    before = peak()
    start = now()
    rate, table, base, m, priors = json.load(sys.stdin)
    model = (
        c.Model(rate, np.asarray(table)),
        unpack(base),
        unpack(m),
        np.asarray(priors),
    )
    jobs = [job(seed + 100 * k, k, n) for k in a.CASES]
    loaded = now()
    cache = prepare(model)
    prepared = now()
    warm = peak()
    rows = [exercise(t, m, arm) for t, m in zip(jobs, cache)]
    end = now()
    return {
        "seed": seed,
        "n": n,
        "arm": arm,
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
            for i in range(len(ARMS)):
                yield seed, n, ARMS[(i + j * 3 + int(n == 1024) * 2) % len(ARMS)]


def measure():
    output = []
    models = {}
    for seed, n, arm in schedule():
        key = seed, name(arm)
        if key not in models:
            models[key] = child("train", seed, key[1])
        train_record = models[key]
        item = child("worker", seed, n, arm, data=train_record["parameters"])
        item.update(
            training={k: v for k, v in train_record.items() if k != "parameters"}
        )
        output.append(item)
    verify(output)
    return output


def verify(rows):
    assert [(r["seed"], r["n"], r["arm"]) for r in rows] == list(schedule())
    for r in rows:
        assert r["peak"] >= r["warm"] >= r["before"] > 0 and len(r["rows"]) == 8
        assert r["total"] == r["prepare"] + r["compile"] + r["serve"]
        assert r["serve"] >= sum(sum(z[0]) for z in r["rows"])
        assert (
            r["training"]["fit"] > 0
            and r["training"]["peak"] >= r["training"]["before"]
        )
        for parts, (hit_x, hit_y, both), count, k in r["rows"]:
            assert (
                len(parts) == 8
                and min(parts) >= 0
                and 0 <= both <= min(hit_x, hit_y) <= r["n"]
            )
            assert max(hit_x, hit_y) <= r["n"] and hit_x + hit_y - both <= r["n"]
            assert 0 <= count <= 2 * r["n"] and 0 <= k <= r["n"]
        if r["arm"] in ARMS[1:5]:
            ref = next(
                t
                for t in rows
                if t["seed"] == r["seed"] and t["n"] == r["n"] and t["arm"] == "memory"
            )
            assert [z[1:] for z in ref["rows"]] == [z[1:] for z in r["rows"]]


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        out = study(SEEDS)
    elif args[0] == "train":
        out = fit_cost(int(args[1]), args[2])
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
