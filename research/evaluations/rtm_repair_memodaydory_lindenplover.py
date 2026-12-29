"""Replay a corrected prior without replacing a response that was actually acquired."""

import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_shorepinehawk as e
from rtm_repair_memodaydory_mistfordfinch import q
from rtm_repair_memodaydory_shorepinehawk import a, d

SEEDS = range(169501001, 169501005)
CPU = range(169541001, 169541004)
ARMS = (
    "memory",
    "direct",
    "dense",
    "replay",
    "external",
    "independent",
    "recent",
    "none",
)


def name(arm):
    return "none" if arm == "none" else "shared"


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def summary(w, x, act, reply, coef, arm):
    # The selected margin is affine in the corrected old posterior.
    t, s = a.terms(w, x)
    r = a.a.mean(w.z.recent.sum(0), w.z.v)
    u = w.z.q
    alpha, delta = coef[:, np.minimum(2, act)]
    avg = alpha + delta * w.d
    contrast = avg * w.d if arm == "independent" else alpha * w.d + delta
    plain = reply * t * avg
    shared = reply * s * contrast
    if arm == "recent":
        return t + s * w.d * r + plain * r + shared, np.zeros_like(u)
    first = act == 0
    second = act == 1
    c = (
        t
        + s * w.d * (1 - u) * r
        + plain * np.where(first, 0.0, np.where(second, r, 2 * u - 1))
    )
    c += shared * np.where(first, u, np.where(second, 1 - u, -(1 - u) * r))
    slope = (
        s * w.d * u
        + plain * first
        + shared * np.where(first, (1 - u) * r, np.where(second, u * r, u))
    )
    return c, slope


def unrolled(w, x, act, reply, coef):
    # Materialize the two possible causes, then combine before reading.
    t, s = a.terms(w, x)
    r = a.a.mean(w.z.recent.sum(0), w.z.v)
    u = w.z.q
    alpha, delta = coef[:, np.minimum(2, act)]
    hi = (1 + w.d) * (alpha + delta) / 2
    lo = (1 - w.d) * (alpha - delta) / 2
    one = reply * t * (hi + lo)
    both = reply * s * (hi - lo)
    o = act == 0
    recent = act == 1
    c = (
        t
        + s * w.d * ((1 - u) * r)
        + one * np.where(o, 0.0, np.where(recent, r, 2 * u - 1))
    )
    c += both * np.where(o, u, np.where(recent, 1 - u, -(1 - u) * r))
    slope = (
        s * w.d * u
        + one * o
        + both * np.where(o, (1 - u) * r, np.where(recent, u * r, u))
    )
    return c, slope


def full(w, x, act, reply, coef, arm):
    m, p, r = d.channels(w, coef, arm == "independent", arm == "recent")
    t, s = a.terms(w, x)
    j = np.minimum(act, 2)
    return t + s * m + reply * (t * a.e.take(p, j) + s * a.e.take(r, j))


def exercise(job, coef, arm, check=False):
    stamps = [now()]
    log = job.hist.ask(True)

    def cause():
        return 2 * a.c.m.filter_state(a.c.m.odds(log, g=0.45), job.h) - 1

    w = a.View(job.w.obs, cause(), job.u, job.lam)
    stamps.append(now())
    if arm == "none":
        act = np.full(job.n, 3)
    elif arm == "recent":
        act = np.ones(job.n, int)
    elif arm == "independent":
        act = a.choice(d.gains(w, d.channels(w, coef, True)))
    else:
        act = e.selection(w, coef, e.expanded if arm == "dense" else d.channels)[0]
    reply = job.ask(act)
    x = job.reveal()
    stamps.append(now())
    ix = np.flatnonzero(w.u > 0.5)
    active = a.view_at(w, ix)
    z = active.z
    reading = x[ix]
    call = act[ix]
    result = reply[ix]
    history = z.old.sum(0)
    correction = -2 * z.old[2]
    cached = None
    if arm == "dense":
        cached = unrolled(active, reading, call, result, coef)
    elif arm != "replay":
        cached = summary(active, reading, call, result, coef, arm)
        if arm == "external":
            cached = np.ascontiguousarray(np.stack(cached))
    stamps.append(now())
    states = []
    err = 0.0
    for j in range(4):
        total = history + correction if j % 2 else history
        if arm == "replay" or check:
            old = z.old.copy()
            if j % 2:
                old[2] *= -1
            edited = active._replace(z=z._replace(old=old), d=cause()[ix])
            ref = full(edited, reading, call, result, coef, arm)
        if arm == "replay":
            margin = ref
        else:
            base, slope = cached
            margin = base + slope * a.a.mean(total, z.u)
        y = np.ones(job.n, int)
        y[ix] = np.where(margin < -a.TOL, -1, 1)
        if check:
            err = max(err, float(abs(ref - margin).max(initial=0.0)))
            np.testing.assert_array_equal(total, old.sum(0))
            np.testing.assert_array_equal(y[ix], np.where(ref < -a.TOL, -1, 1))
        states.append((job.mapped(y), total, margin, act, reply))
        stamps.append(now())
    for one, two in zip(states[:2], states[2:]):
        assert all(np.array_equal(i, j) for i, j in zip(one, two))
    if check:
        return states, err
    orig = states[0][0]
    hits = q.hits(orig == job.mapped(job._answer))
    change = (orig != states[1][0]).reshape(-1, 2)
    stamps.append(now())
    return [np.diff(stamps).tolist(), hits, int(change.sum()), int(change.any(1).sum())]


def trial(seed, k, coef, n=512):
    data = {}
    err = 0.0
    for arm in ARMS:
        job = d.Joint(seed, k, n)
        states, v = exercise(
            job, coef if arm != "none" else np.zeros_like(coef), arm, True
        )
        err = max(err, v)
        if arm == "memory":
            ref = states
        if arm in ARMS[1:5]:
            for nowstate, before in zip(states, ref):
                for pos in (0, 1, 3, 4):
                    np.testing.assert_array_equal(nowstate[pos], before[pos])
                err = max(err, float(abs(nowstate[2] - before[2]).max(initial=0.0)))
        assert err < 2e-12
        y = job.mapped(job._answer)
        old, new = states[0][0], states[1][0]
        right = old == y
        memory = ref[0][0] == y
        group = []
        for label in (0, 1):
            mask = job._kind == label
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
        ]
    return [data, err]


def batch(seed):
    coef = e.train(seed)[0]
    return [trial(seed + 100 * k, k, coef) for k in range(8)]


def study(seeds):
    return [batch(s) for s in seeds]


def fit_cost(seed, kind):
    before = peak()
    start = now()
    coef = e.train(seed)[0] if kind == "shared" else np.zeros((2, 3))
    return {
        "before": before,
        "fit": now() - start,
        "peak": peak(),
        "parameters": coef.tolist(),
    }


def worker(seed, n, arm):
    before = peak()
    start = now()
    params = json.load(sys.stdin)
    jobs = [d.Joint(seed + 100 * k, k, n) for k in range(8)]
    loaded = now()
    coef = np.asarray(params)
    prepared = now()
    warm = peak()
    rows = [exercise(job, coef, arm) for job in jobs]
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
    assert [(record["seed"], record["n"], record["arm"]) for record in rows] == list(
        schedule()
    )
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
            )
            assert [z[1:] for z in ref["rows"]] == [z[1:] for z in record["rows"]]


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
