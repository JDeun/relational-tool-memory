"""Measure deferred block reads and state restoration for a successor task."""

import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_alderharborjay as g
from rtm_repair_memodaydory_alderharborjay import f
from rtm_repair_memodaydory_ebonyheathtern import a, b, c, e
from rtm_repair_memodaydory_mistfordfinch import q
from rtm_repair_memodaydory_rowanfieldwren import d

SEEDS = range(173501001, 173501005)
CPU = range(173541001, 173541004)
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
    return "shared"


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def exercise(job, trained, arm, check=False):
    stamps = [now()]
    coef, model = trained
    w = job.observe()
    stamps.append(now())
    u = e.types(job._episode, model[0])
    active = 1 - 2 * u <= 2 * job.size * b.d.TOL
    act = np.where(active & (arm != "none"), e.h.choose(job.seed, job.n), 3)
    reply = job.ask(act)
    x = job.reveal()
    j = np.minimum(act, 2)
    stamps.append(now())
    if arm == "external":
        parts = e.channels(x, model, 1)
        cache = (parts,)
    elif arm == "replay":
        cache = ()
    else:
        v = f.view(x, model, u)
        if arm == "dense":
            parts = f.channels(v, model[2])
            labels = v.labels
            del v
            cache = (labels, parts)
        else:
            tab = g.bank(model[2])
            cache = (*v, tab)
    stamps.append(now())
    states = []
    err = 0.0
    paths = []
    for pos in range(4):
        old = w.z.old.copy()
        if pos % 2:
            old[2] *= -1
        edited = w._replace(z=w.z._replace(old=old))
        r = c.weights(
            d.channels(edited, coef, arm == "independent", arm == "recent"), j, reply
        )
        if arm == "external":
            out = g.wide(parts, r)
        elif arm == "replay":
            out = g.wide(e.channels(x, model, 1), r)
        elif arm == "dense":
            out = f.vote(labels, c.mix(parts, r))
        else:
            out, mask = g.route(v, tab, r)
            paths.append(mask)
        if check and arm in ARMS[:5]:
            expanded = c.expand(edited, j, reply, coef)
            err = max(err, float(abs(np.asarray(r) - expanded).max()))
            np.testing.assert_array_equal(
                out, g.wide(e.channels(x, model, 1), expanded)
            )
        states.append((out, old.sum(0), np.asarray(r), act, reply))
        stamps.append(now())
    for one, two in zip(states[:2], states[2:]):
        assert all(np.array_equal(i, j) for i, j in zip(one, two))
    for one, two in zip(paths[:2], paths[2:]):
        assert np.array_equal(one, two)
    if check:
        history = (
            *w.z,
            w.d,
            act,
            reply,
            x.task.flag,
            x.task.ans,
            *x.typ,
            *x.log,
            x.order,
            x.inv,
            x.x.left,
            x.x.right,
            x.x.mode,
        )
        moved = int(np.any(paths[0] != paths[1], axis=0).sum()) if paths else 0
        size = [sum(a.nbytes for a in history), sum(a.nbytes for a in cache), moved]
        return states, err, size
    orig = states[0][0]
    hits = q.hits(orig == x.task.target(x.w))
    change = (orig != states[1][0]).reshape(-1, 2)
    stamps.append(now())
    return [np.diff(stamps).tolist(), hits, int(change.sum()), int(change.any(1).sum())]


def trial(seed, k, coef, n=512):
    data = {}
    err = 0.0
    for arm in ARMS:
        job = g.job(seed, k, n)
        states, v, budget = exercise(job, coef, arm, True)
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
            budget,
        ]
    return [data, err]


def batch(seed):
    coef = c.fit(seed)
    return [trial(seed + 100 * k, k, coef) for k in range(8)]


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
    params = [coef.tolist(), typ.rate, typ.table.tolist(), pack(base), pack(op)]
    return {
        "before": before,
        "fit": now() - start,
        "peak": peak(),
        "parameters": params,
    }


def worker(seed, n, arm):
    before = peak()
    start = now()
    coeff, rate, table, base, op = json.load(sys.stdin)
    jobs = [g.job(seed + 100 * k, k, n) for k in range(8)]
    loaded = now()
    coef = (
        np.asarray(coeff),
        (b.c.Model(rate, np.asarray(table)), unpack(base), unpack(op)),
    )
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
