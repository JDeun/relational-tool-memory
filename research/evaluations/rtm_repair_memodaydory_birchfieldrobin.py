"""Correct a source intervention without issuing a counterfactual query."""

import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_bluebaygull as f
import rtm_repair_memodaydory_northshorekite as gate
from rtm_repair_memodaydory_bluebaygull import a, b, d, m, s, t
from rtm_repair_memodaydory_mistfordfinch import c, e, q

SEEDS = range(165501001, 165501005)
CPU = range(165541001, 165541004)
ARMS = ("memory", "direct", "dense", "replay", "residual", "flat", "positive", "output")


def name(arm):
    return "common"


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def train(seed):
    model = b.fit(seed)
    return model, [gate.learn(seed + 100 * k, k, model) for k in a.CASES]


def job(seed, k, n):
    h, _, transfer = gate.config(k)
    return s.Snapshot(seed, n, 8, h, transfer)


def edit(log):
    y = log.copy()
    u = log[12]
    y[12] = np.where(u <= 2, 3 - u, u)
    return y


def advance(p, r, h):
    for v in r:
        w = p * v
        p = h + (1 - 2 * h) * w / (1 - p + w)
    return p


def exercise(sample, model, params, arm, check=False):
    stamps = [now()]
    h, gamma, beta = params
    log = sample.observe()
    x = sample.t
    stamps.append(now())
    cache = f.prepare(x, model, arm != "dense")
    _u, idx, active, _parts = cache
    if arm == "flat":
        active = np.zeros_like(active)
    ids = idx[active]
    stamps.append(now())
    prior = (
        None if arm == "replay" else m.filter_state(m.odds(log[:12, ids], g=gamma), h)
    )
    stamps.append(now())
    states = []
    err = 0.0
    for k in range(4):
        if k:
            log = edit(log)
        if arm == "replay":
            p = m.direct(m.odds(log[:, ids], g=gamma), h)
        else:
            p = advance(prior, m.odds(log[12:, ids], g=gamma), h)
        w = np.full(len(idx), 0.5)
        w[active] = 0.5 + (1.0 if arm == "positive" else beta) * (gate.clip(p) - 0.5)
        y, need = f.decide(x, cache, w, arm)
        if need or check:
            ref = m.direct(m.odds(log, g=gamma), h)
            z = gate.link(
                ref, 0.0 if arm == "flat" else 1.0 if arm == "positive" else beta
            )
            v, p0, _, type_prob = b.features(x, model)
            old, new = b.channels(
                x.x, x.inv, model[2].kernel, v, p0, type_prob
            ).transpose(1, 0, 2)
            if arm == "output":
                old = d.norm(np.where(old.sum(1, keepdims=True) > 0, old, new))
                new = d.norm(new)
            target = t.vote(s.mix((old, new), z))
            if need:
                y = target
            err = max(
                err,
                float(abs(p - ref[ids]).max(initial=0.0)),
                float(abs(s.retention(w[active]) - z[ids]).max(initial=0.0)),
            )
            np.testing.assert_array_equal(y, target)
        states.append((y, log, p, w))
        stamps.append(now())
    for src, dst in zip(states[:2], states[2:]):
        for u1, u2 in zip(src, dst):
            assert np.array_equal(u1, u2)
    if check:
        assert err < 2.0e-12
        return states, err
    orig = states[0][0]
    hits = q.hits(orig == x.task.target(x.w))
    changed = (orig != states[1][0]).reshape(-1, 2)
    stamps.append(now())
    return [
        np.diff(stamps).tolist(),
        hits,
        int(changed.sum()),
        int(changed.any(1).sum()),
    ]


def trial(seed, k, trained, n=512):
    model, params = trained
    data = {}
    err = 0.0
    for arm in ARMS:
        sample = job(seed, k, n)
        states, v = exercise(sample, model, params[k], arm, True)
        err = max(err, v)
        if arm == "memory":
            ref = states
        if arm in ARMS[1:5]:
            for i, j in zip(states, ref):
                np.testing.assert_array_equal(i[0], j[0])
        y = sample.t.task.target(sample.t.w)
        a0, b0 = states[0][0], states[1][0]
        data[arm] = [
            int((a0 != b0).sum()),
            int((a0 != b0).reshape(-1, 2).any(1).sum()),
            q.score(y, a0, b0),
            q.hits(a0 == y),
        ]
    return [data, err]


def batch(seed):
    trained = train(seed)
    return [trial(seed + 100 * k, k, trained) for k in a.CASES]


def study(seeds):
    return [batch(s) for s in seeds]


def pack(op):
    return [op.low, op.high, op.kernel.tolist()]


def unpack(op):
    return e.Fit(op[0], op[1], np.asarray(op[2]))


def fit_cost(seed, kind):
    before = peak()
    start = now()
    (typ, base, op), params = train(seed)
    return {
        "before": before,
        "fit": now() - start,
        "peak": peak(),
        "parameters": [typ.rate, typ.table.tolist(), pack(base), pack(op), params],
    }


def worker(seed, n, arm):
    before = peak()
    start = now()
    rate, table, base, op, params = json.load(sys.stdin)
    jobs = [job(seed + 100 * k, k, n) for k in a.CASES]
    loaded = now()
    model = c.Model(rate, np.asarray(table)), unpack(base), unpack(op)
    prepared = now()
    warm = peak()
    rows = [exercise(sample, model, fit, arm) for sample, fit in zip(jobs, params)]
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
