"""Exact zero updates, sparse retrieval, and full correction costs."""

import itertools
import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_snowcaperobin as s
from rtm_repair_memodaydory_snowcaperobin import q

SEEDS = range(157801001, 157801005)
CPU = range(157841001, 157841004)
ARMS = ("memory", "direct", "dense", "replay", "table", "adapter", "output", "rule")


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def name(arm):
    return arm if arm in ("adapter", "output", "rule") else "memory"


def prepare(trained, arm):
    m, base, ops = trained
    if arm == "rule":
        return (m, None, None, None)
    V = ops[name(arm)]
    if arm in ("dense", "replay"):
        return (m, base, V, None)
    key = np.arange(32)
    x = q.Target(key // 16, (key // 4) % 4, key % 4, False)
    h, d = s.inputs(x)
    cache = h @ base[0], d @ V, s.forward(base, h, d, np.zeros(32), V, name(arm))[0]
    return m, base, V, cache


def index(x, arm):
    valid = (x.left != x.right) & (not x.reset)
    if arm in ("dense", "replay", "table"):
        valid = np.ones_like(valid)
    return np.flatnonzero(valid), 16 * x.mode + 4 * x.left + x.right


def decide(model, arm, x, log, stats, idx):
    m, base, V, cache = model
    active, key = idx
    if arm == "replay":
        r = q.trust(x, q.post(q.replay(m, log), m.switch))
    else:
        partial = q.Target(x.mode[active], x.left[active], x.right[active], x.reset)
        r = q.trust(partial, q.post(q.factors(q.evidence(m, stats[active])), m.switch))
    if arm == "rule":
        ans = x.left.copy()
        ans[active] = np.where(r < 0, x.right[active], x.left[active])
        return ans, None, r
    if cache is None:
        p = s.forward(base, *s.inputs(x), r, V, "memory")[0]
    else:
        t, d, p0 = cache
        p = p0[key]
        if len(active):
            j = key[active]
            z = t[j]
            v = r[:, None] * d[j]
            if name(arm) == "memory":
                z += v
            h = np.maximum(z, 0)
            if arm == "adapter":
                h += v
            h = np.maximum(h @ base[1], 0)
            if arm == "output":
                h += v
            p[active] = s.softmax(h @ base[2])
    return p.argmax(1), p, r


def first(log):
    return q.Log(*(v[:1] for v in log))


def exercise(world, model, arm, check=False):
    x = world.x
    stamps = [now()]
    log = world.record()
    stamps.append(now())
    stats = q.counts(log)
    stamps.append(now())
    idx = index(x, arm)
    stamps.append(now())
    out = decide(model, arm, x, log, stats, idx)
    stamps.append(now())
    states = [out]
    if check:
        history = [(log, stats.copy())]
    for _ in range(3):
        changed = q.edit(log)
        stats += q.counts(first(changed)) - q.counts(first(log))
        log = changed
        states.append(decide(model, arm, x, log, stats, idx))
        stamps.append(now())
        if check:
            history.append((log, stats.copy()))
    assert world.calls == len(x.left) * 8
    for a, b in zip(states[:2], states[2:]):
        for i in (0, 1, 2):
            assert np.array_equal(a[i], b[i])
    if check:
        m, base, V, _ = model
        err = 0.0
        for (trace, stat), (vote, p, r) in zip(history, states):
            assert np.array_equal(stat, q.counts(trace))
            ref = q.trust(x, q.post(q.replay(m, trace), m.switch))
            assert np.allclose(r, ref[idx[0]], atol=2e-12, rtol=0)
            if arm == "rule":
                expect = q.choose(x, ref)
            else:
                full = s.forward(base, *s.inputs(x), ref, V, name(arm))[0]
                err = max(err, float(abs(full - p).max()))
                expect = full.argmax(1)
            assert np.array_equal(vote, expect)
        for a, b in zip(history[:2], history[2:]):
            for x1, x2 in zip(a[0], b[0]):
                np.testing.assert_array_equal(x1, x2)
            np.testing.assert_array_equal(a[1], b[1])
        assert err < 2e-12
        return states, err, len(idx[0])
    orig = states[0][0]
    corrected = states[1][0]
    hits = q.hits(orig == world.answer)
    delta = (orig != corrected).reshape(-1, 2)
    stamps.append(now())
    return (
        [b - a for a, b in itertools.pairwise(stamps)],
        hits,
        int(delta.sum()),
        int(delta.any(1).sum()),
    )


def trial(seed, k, trained, n=512):
    data = {}
    err = 0.0
    for arm in ARMS:
        t = q.World(seed, n, k)
        states, g, active = exercise(t, prepare(trained, arm), arm, True)
        err = max(err, g)
        if arm == "memory":
            reference = states
        if arm in ARMS[1:5]:
            for a, b in zip(reference, states):
                np.testing.assert_array_equal(a[0], b[0])
                err = max(err, float(abs(a[1] - b[1]).max()))
        a, b = states[0][0], states[1][0]
        data[arm] = [
            active,
            int((a != b).sum()),
            q.hits(a == t.answer),
            q.hits(b == t.answer),
        ]
    assert err < 2e-12
    return [data, err]


def batch(seed):
    trained = s.train(seed)
    return [trial(seed + 100 * k, k, trained) for k in q.CASES]


def study(seeds):
    return [batch(seed) for seed in seeds]


def fit_cost(seed, kind):
    before = peak()
    start = now()
    if kind == "rule":
        m, base, ops = q.fit(seed), [], {}
    else:
        m, base, ops = s.train(seed, (kind,))
    return {
        "before": before,
        "fit": now() - start,
        "peak": peak(),
        "parameters": [
            m,
            [a.tolist() for a in base],
            {k: v.tolist() for k, v in ops.items()},
        ],
    }


def worker(seed, n, arm):
    before = peak()
    start = now()
    m, weights, ops = json.load(sys.stdin)
    trained = (
        q.Model(*m),
        list(map(np.asarray, weights)),
        {k: np.asarray(v) for k, v in ops.items()},
    )
    worlds = [q.World(seed + k * 100, n, k) for k in q.CASES]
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
