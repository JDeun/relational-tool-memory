"""Corrected observations under consistent current and recent-version likelihoods."""

import itertools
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

SEEDS = range(173701001, 173701005)
CPU = range(173741001, 173741004)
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


def channel(w, coef, arm):
    if arm != "recent":
        return d.channels(w, coef, arm == "independent")
    old, r = a.a.values(w.z)
    mark = 2 * w.z.q - 1
    X = np.stack((old, r, mark))
    RX = np.stack((old * r, np.ones_like(r), r * mark))
    scale, delta = coef[:, :, None]
    return w.d * r, (scale + delta * w.d) * X, (scale * w.d + delta) * RX


def explicit(w, coef, arm, index, y):
    old, recent = a.a.values(w.z)
    alpha, delta = coef[:, index]
    ans = np.zeros((2, len(y)))
    for o, r, s, t in itertools.product((-1, 1), repeat=4):
        response = t * (r if arm == "recent" or s < 0 else o)
        signal = np.choose(index, [o, r, s])
        prior = (
            (1 + o * old)
            * (1 + r * recent)
            * (w.z.q if s > 0 else 1 - w.z.q)
            * (1 + t * w.d)
            / 8
        )
        state = w.d if arm == "independent" else t
        mass = prior * (1 + y * signal * (alpha + delta * state))
        ans[0] += mass * (0.55 + 0.45 * response)
        ans[1] += mass * (0.45 - 0.45 * response)
    return ans


def prepare(arm, model, x, u):
    if arm == "replay":
        return ()
    if arm == "external":
        return (e.channels(x, model, 1),)
    view = f.view(x, model, u)
    if arm == "dense":
        return (view.labels, f.channels(view, model[2]))
    return view, g.bank(model[2])


def decode(arm, cache, x, model, weights):
    if arm == "replay":
        return g.wide(e.channels(x, model, 1), weights), None
    if arm == "external":
        return g.wide(cache[0], weights), None
    if arm == "dense":
        return f.vote(cache[0], c.mix(cache[1], weights)), None
    return g.route(cache[0], cache[1], weights)


def storage(xs):
    return sum(storage(x) if isinstance(x, tuple) else x.nbytes for x in xs)


def exercise(job, trained, arm, check=False):
    stamp = [now()]
    coef, model = trained
    w = job.observe()
    stamp.append(now())
    u = e.types(job._episode, model[0])
    choose = 1 - 2 * u <= 2 * job.size * b.d.TOL
    act = np.where(choose & (arm != "none"), e.h.choose(job.seed, job.n), 3)
    reply = job.ask(act)
    x = job.reveal()
    index = np.minimum(2, act)
    stamp.append(now())
    cache = prepare(arm, model, x, u)
    stamp.append(now())
    states = []
    reads = []
    error = 0.0
    if check:
        full = e.channels(x, model, 1)
    for flip in (False, True, False, True):
        record = w.z.old.copy()
        if flip:
            record[2] *= -1
        context = w._replace(z=w.z._replace(old=record))
        weights = c.weights(channel(context, coef, arm), index, reply)
        if check:
            alt = explicit(context, coef, arm, index, reply)
            error = max(error, float(abs(alt - np.asarray(weights)).max()))
            assert error < 2e-12 and min(v.min() for v in weights) >= -2e-12
            assert (c.mix(full, alt).sum(1) > 0).all()
        out, read = decode(arm, cache, x, model, weights)
        if read is not None:
            reads.append(read)
        if check:
            np.testing.assert_array_equal(out, g.wide(full, alt))
        states.append((out, record.sum(0), np.array(weights), act, reply))
        stamp.append(now())
    for seq in (reads, states):
        for p, r in zip(seq, seq[2:]):
            if seq is reads:
                assert np.array_equal(p, r)
            else:
                assert all(np.array_equal(q, z) for q, z in zip(p, r))
    if check:
        shared = (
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
        moved = int(np.any(reads[0] != reads[1], axis=0).sum()) if reads else 0
        return states, error, [storage(shared), storage(cache), moved]
    hits = q.hits(states[0][0] == x.task.target(x.w))
    changed = (states[0][0] != states[1][0]).reshape(-1, 2)
    stamp.append(now())
    return [
        np.diff(stamp).tolist(),
        hits,
        int(changed.sum()),
        int(changed.any(1).sum()),
    ]


def trial(seed, k, coef, n=512):
    data = {}
    err = 0.0
    for arm in ARMS:
        job = g.job(seed, k, n)
        states, v, size = exercise(job, coef, arm, True)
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
