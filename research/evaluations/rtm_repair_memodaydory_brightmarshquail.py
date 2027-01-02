"""Correction benchmark for a two-neuron conditional layer and exact compact direct plans."""

import itertools
import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_greyridgewagtail as f
import rtm_repair_memodaydory_swiftbrookteal as d
from rtm_repair_memodaydory_swiftbrookteal import c, q, s

SEEDS = range(159801001, 159801005)
CPU = range(159841001, 159841004)
ARMS = ("memory", "direct", "full", "replay", "exact", "rule", "deep", "adapter")


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def name(arm):
    if arm in ("deep", "adapter"):
        return arm
    return "exact" if arm in ("exact", "rule") else "memory"


def fit(seed, kind):
    if kind in ("deep", "adapter"):
        key = "memory" if kind == "deep" else "adapter"
        return d.fit(seed, (key,))
    model = q.fit(seed)
    gain = f.EXACT if kind == "exact" else f.fit_gain(model, seed)
    return model, [], {"gain": np.asarray(gain)}, c.calibrate(seed)


def prepare(trained, arm):
    m, base, ops, cal = trained
    if arm in ("deep", "adapter"):
        key = "memory" if arm == "deep" else "adapter"
        v = ops[key]
        codes = np.arange(32)
        h, t = s.inputs(q.Target(codes // 16, (codes // 4) % 4, codes % 4, False))
        return m, base, v, cal, (h @ base[0], t @ v[:4], t @ v[4:])
    return m, [], float(ops["gain"]), cal, None


def compact(x, r, w, cal, coin):
    eq = x.left == x.right
    l = np.where(eq, 0.57642 / 0.71656, (0.12258 + 0.081 * r) / 0.28344)
    y = np.where(eq, 0.57642 / 0.71656, (0.12258 - 0.081 * r) / 0.28344)

    def best(t):
        left = (x.mode == 0) * t[:, 0] + l * t[:, 1]
        right = (x.mode == 1) * t[:, 0] + y * t[:, 1]
        return np.maximum(left, right)

    a = best(w)
    b = best(w * cal.reply[:, 0]) + best(w * cal.reply[:, 1])
    val = np.column_stack([a[1::2] * b[::2], a[::2] * b[1::2]])
    return c.select(val.ravel(), coin), val


def first(log):
    return q.Log(*(v[:1] for v in log))


def decide(job, model, arm, log, stats, w, key, side, ans):
    m, base, V, cal, cache = model
    x = job.x
    like = q.replay(m, log) if arm == "replay" else q.factors(q.evidence(m, stats))
    r = q.trust(x, q.post(like, m.switch))
    if arm == "rule" or (side is None and arm == "full"):
        terms = np.stack([s.O[job.general], c.tool(x, r)], 1)
    if side is None:
        if arm in ("full", "rule"):
            side = c.plan(terms, w, cal, job.coin)[0]
        else:
            side = compact(x, r, w, cal, job.coin)[0]
        ans = job.ask(side)
    post = c.update(cal, w, side, ans)
    u = post[:, 1]
    if cache is not None:
        z, g, h = cache
        a = z[key] + (1 - u)[:, None] * base[0][9]
        b = (r * u)[:, None] * g[key] + (u * (1 - u))[:, None] * h[key]
        if arm == "deep":
            a += b
        a = np.maximum(0, a)
        if arm == "adapter":
            a += b
        a = np.maximum(0, a @ base[1])
        p = s.softmax(a @ base[2])
        vote = p.argmax(1)
    elif arm == "rule":
        p = c.blend(terms, post)
        vote = p.argmax(1)
    elif arm in ("direct", "exact"):
        vote = f.direct(x, r, u, V)
        p = vote
    else:
        p = f.layer(x, r, u, V)
        vote = p.argmax(1)
    return vote, p, r, u, side, ans


def target(job):
    return np.where(job._t, job.w.answer, job.general)


def exercise(job, model, arm, check=False):
    m, base, V, cal, _ = model
    x = job.x
    stamps = [now()]
    log = job.w.record()
    stamps.append(now())
    stats = q.counts(log)
    stamps.append(now())
    key = 16 * x.mode + 4 * x.left + x.right
    w = c.prior(cal, job.flag, job.known)
    stamps.append(now())
    out = decide(job, model, arm, log, stats, w, key, None, None)
    stamps.append(now())
    side, ans = out[-2:]
    states = [out]
    if check:
        history = [(log, stats.copy())]
    for _ in range(3):
        changed = q.edit(log)
        stats += q.counts(first(changed)) - q.counts(first(log))
        log = changed
        ans = 1 - ans
        states.append(decide(job, model, arm, log, stats, w, key, side, ans))
        stamps.append(now())
        if check:
            history.append((log, stats.copy()))
    assert job.w.calls == len(x.left) * 8 and job.calls == len(x.left) // 2
    for a, b in zip(states[:2], states[2:]):
        for v, z in zip(a, b):
            assert np.array_equal(v, z)
    if check:
        err = 0.0
        for (trace, stat), (vote, p, r, u, side, ans) in zip(history, states):
            np.testing.assert_array_equal(stat, q.counts(trace))
            ref = q.trust(x, q.post(q.replay(m, trace), m.switch))
            post = c.update(cal, c.prior(cal, job.flag, job.known), side, ans)
            np.testing.assert_array_equal(u, post[:, 1])
            if arm in ("deep", "adapter"):
                full = s.forward(
                    base,
                    *d.features(x, ref, u),
                    V,
                    "memory" if arm == "deep" else "adapter",
                )[0]
                err = max(err, float(abs(full - p).max()))
                expect = full.argmax(1)
            elif arm == "rule":
                expect = c.blend(
                    np.stack([s.O[job.general], c.tool(x, ref)], 1), post
                ).argmax(1)
            else:
                expect = f.direct(x, ref, u, V)
            err = max(err, float(abs(r - ref).max()))
            np.testing.assert_array_equal(vote, expect)
        r = states[0][2]
        a, b = compact(x, r, w, cal, job.coin)
        i, j, _ = c.plan(
            np.stack([s.O[job.general], c.tool(x, r)], 1), w, cal, job.coin
        )
        np.testing.assert_array_equal(a, i)
        np.testing.assert_array_equal(a, side)
        err = max(err, float(abs(b - j).max()))
        for a, b in zip(history[:2], history[2:]):
            for v, z in zip(a[0], b[0]):
                np.testing.assert_array_equal(v, z)
            np.testing.assert_array_equal(a[1], b[1])
        assert err < 2.0e-12
        return states, err
    orig = states[0][0]
    corrected = states[1][0]
    hits = q.hits(orig == target(job))
    delta = (orig != corrected).reshape(-1, 2)
    stamps.append(now())
    return (
        [b - a for a, b in itertools.pairwise(stamps)],
        hits,
        int(delta.sum()),
        int(delta.any(1).sum()),
    )


def trial(seed, k, trained, n=512):
    err = 0.0
    data = {}
    for arm in ARMS:
        job = c.Job(seed, n, k)
        states, g = exercise(job, prepare(trained[name(arm)], arm), arm, True)
        err = max(err, g)
        if arm == "memory":
            reference = states
        np.testing.assert_array_equal(states[0][-2], reference[0][-2])
        if arm in ARMS[1:4]:
            for a, b in zip(reference, states):
                np.testing.assert_array_equal(a[0], b[0])

        a, b = states[0][0], states[1][0]
        data[arm] = [
            int((a != b).sum()),
            int((a != b).reshape(-1, 2).any(1).sum()),
            q.score(target(job), a, b),
            q.hits(a == target(job)),
        ]
    assert err < 2e-12
    return [data, err]


def batch(seed):
    trained = {k: fit(seed, k) for k in ("memory", "exact", "deep", "adapter")}
    return [trial(seed + 100 * k, k, trained) for k in c.CASES]


def study(seeds):
    return [batch(seed) for seed in seeds]


def fit_cost(seed, kind):
    before = peak()
    start = now()
    m, base, ops, cal = fit(seed, kind)
    return {
        "before": before,
        "fit": now() - start,
        "peak": peak(),
        "parameters": [
            m,
            [a.tolist() for a in base],
            {k: v.tolist() for k, v in ops.items()},
            [a.tolist() for a in cal],
        ],
    }


def worker(seed, n, arm):
    before = peak()
    start = now()
    m, weights, ops, cal = json.load(sys.stdin)
    trained = (
        q.Model(*m),
        list(map(np.asarray, weights)),
        {k: np.asarray(v) for k, v in ops.items()},
        c.Cal(*map(np.asarray, cal)),
    )
    worlds = [c.Job(seed + k * 100, n, k) for k in c.CASES]
    loaded = now()
    model = prepare(trained, arm)
    prepared = now()
    warm = peak()
    rows = [exercise(world, model, arm) for world in worlds]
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
        if r["arm"] in ARMS[1:4]:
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
