"""Lossless per-incident state and homogeneous joint decisions, on one CPU."""

import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_mistmeadowdove as d
from rtm_repair_memodaydory_dawnmarshrail import peak
from rtm_repair_memodaydory_mistmeadowdove import ALPHA, a, b, c, e
from rtm_repair_memodaydory_pearlcoot import STEPS

SEEDS = range(151901001, 151901005)
CPU = range(151931001, 151931004)
ARMS = (
    "memory",
    "direct",
    "handoff",
    "replay",
    "literal",
    "variance",
    "old",
    "adapter",
)


def compact(row):
    q = row[..., :3]
    return q, 7 * q - 15 * row[..., 3:]


def cross(left, right, w):
    q, f = left
    r, g = right
    u, v = q @ w, f @ w
    return ((u * r).sum(-1), (v * r).sum(-1), (u * g).sum(-1), (v * g).sum(-1))


def choose(plan, idx, obs, p, coin, w):
    # The complementary response is the observation's mass minus the first reply.
    # A mismatching pair cannot be a copy, so its probe has zero value.
    both, no, _ = b.ending(plan, idx, obs, p)
    l = compact(both[:, 0])
    r = compact(both[:, 1])
    u = cross(l, r, w)
    normal = u[0] * 192**2
    baseline = a.surplus(*u[1:])

    def gain(one):
        return (
            a.surplus(*one[1:])
            + a.surplus(*(u[j] - one[j] for j in (1, 2, 3)))
            - baseline
        ) / normal

    left = gain(cross(compact(no[:, 0]), r, w))
    right = gain(cross(l, compact(no[:, 1]), w))
    gap = np.where(obs[:, 1] == 2, 0, right) - np.where(obs[:, 0] == 2, 0, left)
    return np.where(np.abs(gap) <= b.TOL, coin, gap > 0).astype(np.intp)


def pack(log):
    return np.stack(
        [
            r.a[:, 0]
            + 2 * r.a[:, 1]
            + 4 * r.b[:, 0]
            + 8 * r.b[:, 1]
            + 16 * r.selected
            + 32 * r.reply
            for r in log
        ]
    ).astype(np.uint8)


def unpack(buf):
    log = []
    ix = np.arange(buf.shape[1])
    for row in buf:
        a0 = (row[:, None] & np.array([1, 2])) != 0
        b0 = (row[:, None] & np.array([4, 8])) != 0
        sel = (row >> 4) & 1
        reply = (row & 32) != 0
        y = c.symbol(a0, b0)
        y[ix, sel] += np.where(y[ix, sel] == 2, 0, 3 + 2 * (reply != b0[ix, sel]))
        log.append(c.Entry(a0, b0, sel, reply, y))
    return tuple(log)


def flip(buf, idx):
    old = buf[0]
    sel = (old >> 4) & 1
    same = (((old >> sel) ^ (old >> (sel + 2))) & 1) == 0
    before = ((old >> (sel + 2)) ^ (old >> 5)) & 1
    diff = np.where(same, np.where(before == 1, -2, 2), 0) * 7**5
    y = idx.copy()
    y[np.arange(len(sel)), sel] += diff.astype(np.int32)
    updated = buf.copy()
    updated[0] ^= 32
    return updated, y


def transfer(buf, idx, arm):
    if arm not in ("handoff", "replay"):
        return buf, idx
    raw = buf.tobytes()
    records = np.frombuffer(raw, dtype=np.uint8).reshape(buf.shape)
    if arm == "replay":
        return records, c.address(unpack(records))
    address = idx.tobytes()
    return records, np.frombuffer(address, dtype=np.int32).reshape(idx.shape)


def read(bundle, buf, x, sig, arm):
    p, coef, plan, prior, w = bundle
    if arm == "adapter":
        return b.residual(p, coef, unpack(buf), sig >= 2, (sig % 2) > 0) > 0.5
    v = e.moments(plan, x)
    if arm == "literal":
        z = a.best(b.observation_mass(d.normalize(v, prior), sig))
    else:
        _, m, n, k = cross(compact(v[:, 0]), compact(v[:, 1]), w)
        z = a.classify(m, n, k, *sig.T)
    return np.column_stack([z >= 2, z % 2 == 1])


def last(t, bundle, x, arm):
    p, _, plan, prior, w = bundle
    obs = c.symbol(*t.read(5))
    coin = t.coins[5][:, 0]
    if arm == "variance":
        return c.choose(plan.gain[5], x, obs, coin, "best")
    if arm == "literal":
        return b.choose(d.score(b.ending(plan, x, obs, p), prior, True), coin)
    return choose(plan, x, obs, p, coin, w)


def bundle(p, coef, plan, prior):
    return p, coef, plan, prior, prior / np.outer(ALPHA, ALPHA)


def exercise(t, model, arm, check=False):
    _, _, plan, _, _ = model
    t0 = now()
    n = len(t.coins[0])
    x = np.zeros((n, 2), np.int32)
    log = []
    times = [0, 0]
    mark = t0
    for i in range(6):
        if i == 5:
            sel = last(t, model, x, arm)
        else:
            sel = c.choose(
                plan.gain[i], x, c.symbol(*t.read(i)), t.coins[i][:, 0], "best"
            )
        s = now()
        times[0] += s - mark
        row = c.step(t, i, sel)
        log.append(row)
        x = x * 7 + row.digit
        mark = now()
        times[1] += mark - s
    records = pack(log)
    s = now()
    times.append(s - mark)
    records, x = transfer(records, x, arm)
    mark = now()
    times.append(mark - s)
    sig = b.observe_target(t)
    pred = read(model, records, x, sig, arm)
    s = now()
    times.append(s - mark)
    states = [(records, x, pred)]
    for _ in range(3):
        records, x = flip(records, x)
        records, x = transfer(records, x, arm)
        result = read(model, records, x, sig, arm)
        mark = now()
        times.append(mark - s)
        states.append((records, x, result))
        s = now()
    for j in range(2):
        assert all(np.array_equal(v, u) for v, u in zip(states[j], states[j + 2]))
    assert t.calls == 6 * n and states[0][0].nbytes == 6 * n and x.nbytes == 8 * n
    if check:
        for v, r in zip(log, unpack(states[0][0])):
            for orig, copy in zip(v, r):
                np.testing.assert_array_equal(orig, copy)
        for buf, addr, _ in states:
            np.testing.assert_array_equal(c.address(unpack(buf)), addr)
        return states
    return (
        times,
        b.hits(pred == t.truth[6]),
        int(np.sum(states[1][2] != pred)),
        int(sum(z.selected.sum() for z in log)),
    )


def trial(s, case, model, n=2048):
    out = []
    for arm in ARMS[:5]:
        t = b.Tool(np.random.default_rng(s), (n, 2), case, 6)
        runs = exercise(t, model, arm, True)
        if not out:
            ref = runs
        for original, new in zip(ref, runs):
            for left, right in zip(original, new):
                np.testing.assert_array_equal(left, right)
        out.append(b.hits(runs[0][2] == t.truth[6]))
    return {"hits": out, "edited": int((runs[0][2] != runs[1][2]).sum()), "size": n}


def study(seeds):
    out = []
    for s in seeds:
        p, coef, plan, prior, _ = d.train(s, False)
        model = bundle(p, coef, plan, prior)
        out.append([trial(s + 100 * j, case, model) for j, case in enumerate(d.CASES)])
    return out


def fit_cost(s, kind):
    before = peak()
    mark = now()
    if kind == "old":
        p, coef = b.train(s, False)
        prior = d.OLD
    else:
        p, coef, _, prior, _ = d.train(s, kind == "adapter")
    return {
        "fit": now() - mark,
        "before": before,
        "peak": peak(),
        "parameters": [p, None if coef is None else coef.tolist(), prior.tolist()],
    }


def worker(seed, n, arm):
    before = peak()
    start = now()
    params, coef, prior = json.load(sys.stdin)
    p = b.Params(*params)
    prior = np.array(prior)
    if coef is not None:
        coef = np.asarray(coef)
    streams = [
        b.Tool(np.random.default_rng(seed + 100 * (i + 1)), (n, 2), d.CASES[i], 6)
        for i in range(8)
    ]
    loaded = now()
    model = bundle(p, coef, e.build(p), prior)
    prepared = now()
    warm = peak()
    records = [exercise(t, model, arm) for t in streams]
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
        "total": end - start,
        "serve": end - prepared,
        "rows": records,
    }


def child(*args, data=None):
    return json.loads(
        subprocess.check_output(
            [sys.executable, __file__, *map(str, args)], input=json.dumps(data).encode()
        )
    )


def schedule():
    for j, s in enumerate(CPU):
        for n in (128, 2048):
            for i in range(len(ARMS)):
                yield s, n, ARMS[(i + j * 3 + int(n == 2048) * 2) % len(ARMS)]


def measure():
    output = []
    models = {}
    for s, n, arm in schedule():
        key = s, arm if arm in ("adapter", "old") else "common"
        if key not in models:
            models[key] = child("train", s, key[1])
        train_record = models[key]
        item = child("worker", s, n, arm, data=train_record["parameters"])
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
        for parts, (x, y, both), count, k in r["rows"]:
            assert (
                len(parts) == 8 and min(parts) >= 0 and 0 <= both <= min(x, y) <= r["n"]
            )
            assert max(x, y) <= r["n"] and x + y - both <= r["n"]
            assert 0 <= count <= 2 * r["n"] and 0 <= k <= r["n"] * STEPS
        if r["arm"] in ("direct", "handoff", "replay", "literal"):
            q = next(
                t
                for t in rows
                if t["seed"] == r["seed"] and t["n"] == r["n"] and t["arm"] == "memory"
            )
            assert [z[1:] for z in q["rows"]] == [z[1:] for z in r["rows"]]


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
