"""Correct a past observation while keeping the actually selected check fixed."""

import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_aldercrestrail as task
import rtm_repair_memodaydory_cedarplainmartin as probe
import rtm_repair_memodaydory_driftrockjay as g
import rtm_repair_memodaydory_rosebaywarbler as ctx
from rtm_repair_memodaydory_driftrockjay import b, f, r
from rtm_repair_memodaydory_mistfordfinch import a, c, e, q

SEEDS = range(167501001, 167501005)
CPU = range(167541001, 167541004)
ARMS = (
    "memory",
    "direct",
    "dense",
    "replay",
    "residual",
    "dynamic",
    "recent",
    "single",
)


def name(arm):
    if arm in ARMS[:5]:
        return "both"
    if arm == "single":
        return "first"
    return "none"


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def train(seed, kind="both"):
    return b.fit(seed), (
        f.train(seed)[0] if kind != "none" else None,
        r.train(seed, True)[0] if kind == "both" else None,
    )


def job(seed, k, n):
    rng = np.random.default_rng(seed)
    w = ctx.World(rng, 2 * n, ctx.PARAM[2], g.FLIPPED[k])
    obj = task.Case(rng, n, 8, w, 0.05)
    return w, obj, seed, k, n


def edit(z):
    xx = z.old.copy()
    xx[2] *= -1
    return z._replace(old=xx)


def advance(net, x, split, h=None):
    w = net[0]
    if h is None:
        h = np.zeros((x.shape[1], r.WIDTH))
    for step in x:
        h = (
            np.tanh(step @ w[:6] + h @ w[6:])
            if split
            else np.tanh(np.column_stack([step, h]) @ w)
        )
    return h


def included(z, act, reply):
    t = 0.6 * reply
    q = z.q
    return z._replace(q=np.where(act == 2, q * (1 + t) / (1 + t * (2 * q - 1)), q))


def read(z, act, reply, net, h0, split):
    h = advance(net, r.inputs(z)[0 if h0 is None else 2 :], split, h0)
    w = net[1]
    prob = r.softmax(
        h @ w[:-1] + w[-1] if split else np.column_stack([h, np.ones(len(h))]) @ w
    )
    o, l = ctx.values(z)
    for j, x in enumerate((o, l)):
        k = act == j
        t = 0.6 * reply[k]
        x[k] = (x[k] + t) / (1 + t * x[k])
    return prob[:, 0] * o + prob[:, 1] * l, h


def exercise(sample, model, params, arm, check=False):
    stamps = [now()]
    w, obj, seed, k, n = sample
    log = obj.observe()
    x = obj.t
    matches = g.history(seed, k, n)
    z = g.calibrated(w, g.estimate(matches)) if arm != "recent" else w.obs
    stamps.append(now())
    first, second = params
    if arm == "recent":
        act = np.ones(2 * n, dtype=int)
    elif arm == "dynamic":
        act = f.cost(*probe.expected(*probe.stats(z))).round(12).argmin(1)
    elif arm == "direct":
        act = r.expanded(first, r.inputs(z)).argmax(1)
    else:
        act = f.policy(z, first)
    reply = probe.Check(w, seed).ask(act)
    neural = name(arm) == "both"
    if neural:
        z = included(z, act, reply)
    stamps.append(now())
    split = arm == "direct"
    prior = (
        advance(second, r.inputs(z)[:2], split) if neural and arm != "replay" else None
    )
    parts = task.masses(x, model) if arm != "dense" else None
    odds = task.m.odds(log, g=0.45)
    p = task.m.direct(odds) if split else task.m.filter_state(odds)
    stamps.append(now())
    states = []
    err = 0.0
    for j in range(4):
        if j:
            z = edit(z)
        if neural:
            beta, h = read(z, act, reply, second, prior, split)
        elif arm == "recent":
            recent = ctx.mean(z.recent.sum(0), z.v)
            beta = h = (recent + 0.6 * reply) / (1 + 0.6 * reply * recent)
        else:
            beta = h = f.posterior(z, act, reply)
        old, new = parts if parts is not None else task.masses(x, model)
        if arm == "residual":
            v = task.gate.link(p, beta)[:, None]
            y = task.t.vote(0.5 * (old + new) + (v - 0.5) * (old - new))
        else:
            y = task.vote((old, new), p, beta)
        if check and neural:
            ref, hidden = read(z, act, reply, second, None, True)
            err = max(err, float(abs(beta - ref).max()), float(abs(h - hidden).max()))
            np.testing.assert_array_equal(
                y, task.vote((old, new), task.m.direct(odds), ref)
            )
        states.append((y, z.old, h, beta, act, reply))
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
        states, v = exercise(sample, model, params, arm, True)
        err = max(err, v)
        if arm == "memory":
            ref = states
        if arm in ARMS[1:5]:
            for i, j in zip(states, ref):
                for slot in (0, 1, 4, 5):
                    np.testing.assert_array_equal(i[slot], j[slot])
                for slot in (2, 3):
                    err = max(err, float(abs(i[slot] - j[slot]).max()))
                assert err < 2e-12
        y = sample[1].t.task.target(sample[1].t.w)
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
    (typ, base, op), params = train(seed, kind)
    return {
        "before": before,
        "fit": now() - start,
        "peak": peak(),
        "parameters": [
            typ.rate,
            typ.table.tolist(),
            pack(base),
            pack(op),
            [None if p is None else [z.tolist() for z in p] for p in params],
        ],
    }


def worker(seed, n, arm):
    before = peak()
    start = now()
    rate, table, base, op, params = json.load(sys.stdin)
    jobs = [job(seed + 100 * k, k, n) for k in a.CASES]
    loaded = now()
    model = c.Model(rate, np.asarray(table)), unpack(base), unpack(op)
    params = [None if p is None else [np.asarray(z) for z in p] for p in params]
    prepared = now()
    warm = peak()
    rows = [exercise(sample, model, params, arm) for sample in jobs]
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
