"""Two ledgers, one joint correction and common sparse or dense implementations."""

import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_mosscoastowl as g
from rtm_repair_memodaydory_mosscoastowl import a, c, d, e, f, q

SEEDS = range(161501001, 161501005)
CPU = range(161541001, 161541004)
ARMS = ("memory", "direct", "dense", "replay", "fast", "count", "moment", "output")


def name(arm):
    return arm if arm in ("count", "moment") else "memory"


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def train(seed, kind):
    result = []
    for group in (0, 1):
        if kind == "moment":
            base, _ = f.data(seed, group)
            op = base
        else:
            base, op, _ = f.train(seed, group, kind)
        result.append((base, op))
    return c.fit(seed), result


def prepare(model, arm):
    typ, pairs = model
    maps = []
    for k in a.CASES:
        n = d.SIZE[k % 4]
        base, op = pairs[k // 4]
        prior = e.kernel(base, n)
        mat = e.kernel(op, n)
        if arm in ("dense", "replay"):
            info = mat
        else:
            key, t, gen = g.table(mat)
            if arm == "memory":
                info = key, t[:, 0] + t[:, 1], t[:, 0] - t[:, 1], gen
            else:
                if arm == "output":
                    t = t / np.where(
                        t.sum(2, keepdims=True) > 0, t.sum(2, keepdims=True), 1.0
                    )
                info = key, t, gen
        maps.append((typ, base, prior, mat, info))
    return maps


def cut(x, part):
    return type(x)(*(v[part] for v in x))


def accum(m, typ, log):
    _, base, mat, _, _ = m
    return a.evidence(typ).sum(0), d.stats(log, e.evidence(base, mat, log))


def run(job, m, arm, idx, arr):
    t, w = job
    kind, base, _, mat, cache = m
    delta, stat = arr
    p = d.prob(base, w.x, stat)
    cp = 1 / (1 + np.exp(-delta * np.log(kind.rate / (1 - kind.rate))))
    u = c.u(t, kind, cp)
    P = p[:, None]
    U = u[:, None]
    if arm in ("dense", "replay"):
        G = np.arange(w.size) == g.general(w.x)[:, None]
        z = g.internal(d.rows(mat, w.x), G, p, u)
        return d.vote(z), p, cp, u, z
    if arm == "memory":
        key, plus, diff, gen = cache
        b = plus[idx] + (2 * P - 1) * diff[idx]
        raw = np.maximum(0, U * b + (1 - U) * b.sum(1, keepdims=True) * gen[idx])
        z = d.norm(raw)
        vote = d.vote(z)
    else:
        key, values, gen = cache
        v = values[idx]
        b = P * v[:, 0] + (1 - P) * v[:, 1]
        if arm == "fast":
            scale = b.sum(1, keepdims=True)
            z = U * b + (1 - U) * scale * gen[idx]
            vote = (z >= z.max(1, keepdims=True) - d.TOL * scale).argmax(1)
        else:
            z = U * d.norm(b) + (1 - U) * gen[idx]
            vote = d.vote(z)
    return key[idx, vote], p, cp, u, z


def exercise(job, m, arm, check=False):
    t, w = job
    stamps = [now()]
    typ = t.past.run("flip")
    log = w.record()
    stamps.append(now())
    if arm != "replay":
        rest = accum(m, cut(typ, slice(1, None)), cut(log, slice(1, None)))
    else:
        rest = None
    stamps.append(now())
    idx = g.index(w.x, w.size) if arm not in ("dense", "replay") else None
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
        vals = run(job, m, arm, idx, arr)
        states.append((*vals, *arr))
        if check:
            traces.append((typ, log))
        stamps.append(now())
    assert t.past.calls == len(w.answer) * 8 and w.calls == t.past.calls
    for z, y in zip(states[:2], states[2:]):
        for v, b in zip(z, y):
            assert np.array_equal(v, b)
    if check:
        kind, base, prior, mat, info = m
        err = 0.0
        for z, y in zip(traces[:2], traces[2:]):
            for u1, u2 in zip(z, y):
                for l, r in zip(u1, u2):
                    assert np.array_equal(l, r)
        for (ty, lg), (ans, p, cp, u, z, delta, stat) in zip(traces, states):
            pr = e.belief(base, prior, w.x, lg)
            pc = c.posterior(kind.rate, ty)
            post = c.u(t, kind, pc)
            row = d.rows(mat, w.x)
            if arm == "output":
                row = d.norm(row)
            ref = g.dense(row, np.arange(w.size) == g.general(w.x)[:, None], pr, post)
            if idx is not None:
                full = np.zeros((len(p), w.size + 1))
                np.put_along_axis(
                    full, info[0][idx], d.norm(z) if arm == "fast" else z, axis=1
                )
                z = full[:, :-1]
            err = max(
                err,
                *(
                    float(abs(l - r).max())
                    for l, r in ((post, u), (pr, p), (pc, cp), (ref, z))
                ),
            )
            np.testing.assert_array_equal(ans, d.vote(ref))
        assert err < 2.0e-12
        return states, err
    y = t.target(w)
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
        job = g.job(seed, k, n)
        states, v = exercise(job, maps[arm][k], arm, True)
        err = max(err, v)
        if arm == "memory":
            ref = states
        if arm in ARMS[1:5]:
            for i, j in zip(states, ref):
                np.testing.assert_array_equal(i[0], j[0])
        y = job[0].target(job[1])
        a0, b0 = states[0][0], states[1][0]
        data[arm] = [
            int((a0 != b0).sum()),
            int((a0 != b0).reshape(-1, 2).any(1).sum()),
            q.score(y, a0, b0),
            q.hits(a0 == y),
        ]
    return [data, err]


def batch(seed):
    kinds = {k: train(seed, k) for k in ("memory", "count", "moment")}
    maps = {k: prepare(kinds[name(k)], k) for k in ARMS}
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
    typ, pairs = train(seed, kind)
    return {
        "before": before,
        "fit": now() - start,
        "peak": peak(),
        "parameters": [
            typ.rate,
            typ.table.tolist(),
            [[pack(m), pack(o)] for m, o in pairs],
        ],
    }


def worker(seed, n, arm):
    before = peak()
    start = now()
    rate, table, pairs = json.load(sys.stdin)
    model = c.Model(rate, np.asarray(table)), [(unpack(m), unpack(o)) for m, o in pairs]
    jobs = [g.job(seed + 100 * k, k, n) for k in a.CASES]
    loaded = now()
    cache = prepare(model, arm)
    prepared = now()
    warm = peak()
    rows = [exercise(job, m, arm) for job, m in zip(jobs, cache)]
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
