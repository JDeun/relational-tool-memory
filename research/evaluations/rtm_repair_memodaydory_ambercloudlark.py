"""Local correction of an identified peer relationship with just two ratios per visit."""

import itertools
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_hazelgrovesnipe as z
from rtm_repair_memodaydory_hazelgrovesnipe import b, c, e, m, tree, u, y

SEEDS = range(156601001, 156601005)
CPU = range(156641001, 156641004)
ARMS = (
    "memory",
    "direct",
    "store",
    "address",
    "replay",
    "current",
    "fresh",
    "variance",
)


def inputs(seed, n, k):
    (tags, stream), _, _ = z.scenarios(seed, n, k)
    return tags, stream, k == 9


def unpack(buf):
    return c.address(u.unpack(buf.transpose(1, 0, 2).reshape(4, -1))).reshape(
        len(buf), -1, 2
    )


def factor(model, index, tags):
    prob = model.base.prior.ravel()
    likes = z.evidence(model.lookup, index)
    rows, _ = z.session(likes, tags, prob, model.eps)
    v = np.einsum("nki,ni->nk", rows, likes[-1])
    assert np.all(v > 0)
    return v[:, :2] / v[:, 3, None]


def compact(model, ratios, fixed, new):
    r = model.base.prior.ravel()
    if new:
        w = np.broadcast_to(model.weight, (len(fixed), 4))
    else:
        factors = np.column_stack(
            (ratios.prod(0), ratios.mean(-1).prod(0), np.ones(len(fixed)))
        )
        w = z.normalize(factors * model.weight)
    a, b0, mixed, ind = w.T
    return (
        (a + mixed / 2)[:, None] * fixed
        + (b0 + mixed / 2)[:, None] * fixed[:, y.PERM]
        + ind[:, None] * r
    )


def full(model, index, tags, new):
    values = z.evidence(model.lookup, index)
    past, priors, _ = z.records(values, tags, model.base.prior.ravel(), model.eps)
    weight = np.broadcast_to(model.weight, past.shape[1:])
    if not new:
        for row in past:
            weight = z.normalize(weight * row)
    return z.prior(weight, priors)


def current(model, index, tags):
    r = model.base.prior.ravel()
    rows, _ = z.session(z.evidence(model.lookup, index), tags, r, model.eps)
    return rows[:, 0].copy()


def decide(t, model, idx, prob, arm):
    p, _, plan, _, _ = model.base
    obs = c.symbol(*t.read(5))
    if arm == "variance":
        pick = c.choose(plan.gain[5], idx, obs, t.coins[5][:, 0], "best")
    else:
        pick = z.action(t, idx, obs, p, plan, prob)
    row = c.step(t, 5, pick)
    ad = idx * 7 + row.digit
    answer = b.joint(m.normalize(e.moments(plan, ad), prob), b.observe_target(t))
    return prob, pick, row.reply, ad, answer


def exercise(pair, model, arm, check=False):
    tags, stream, new = pair
    _p, _, plan, R, _ = model.base
    n = tags.shape[2]
    stamps = [now()]
    buf, addr = z.history(stream, plan, n)
    stamps.append(now())
    t = next(stream)
    prefix, idx = b.prefix(t, plan)
    prefix_buf = u.pack(prefix)
    stamps.append(now())
    small = arm in ("memory", "direct", "variance")
    if small:
        ratios = np.stack([factor(model, addr[j], tags[j]) for j in range(6)])
        fixed = current(model, addr[-1], tags[-1])
        assert ratios.nbytes == 96 * n and fixed.nbytes == 72 * n
    if arm == "current":
        before = compact(model, None, current(model, addr[-1], tags[-1]), True)
    if arm == "fresh":
        before = np.broadcast_to(R.ravel(), (n, 9))
    if arm == "store":
        likes = z.evidence(model.lookup, addr)
    if arm != "address":
        del addr
    stamps.append(now())

    def evaluate():
        if small:
            return compact(model, ratios, fixed, new)
        if arm in ("current", "fresh"):
            return before
        if arm == "replay":
            return full(model, np.stack([unpack(row) for row in buf]), tags, new)
        if arm == "address":
            return full(model, addr, tags, new)
        past, rows, _ = z.records(likes, tags, R.ravel(), model.eps)
        w = (
            np.broadcast_to(model.weight, past.shape[1:])
            if new
            else z.normalize(past.prod(0) * model.weight)
        )
        return z.prior(w, rows)

    prob = evaluate()
    stamps.append(now())
    pred = decide(t, model, idx, prob, arm)
    states = [pred]
    stamps.append(now())
    if check:
        logs = [buf.copy()]
    for _ in range(3):
        buf[5, -1, 0] ^= 32
        if small:
            ratios[5] = factor(model, unpack(buf[5]), tags[5])
        if arm == "store":
            likes[5] = z.evidence(model.lookup, unpack(buf[5]))
        if arm == "address":
            addr[5] = unpack(buf[5])
        states.append(decide(t, model, idx, evaluate(), arm))
        stamps.append(now())
        if check:
            logs.append(buf.copy())
    assert (
        t.calls == 9 * n
        and buf.nbytes == 224 * n
        and tags.nbytes == 56 * n
        and prefix_buf.nbytes == 5 * n
    )
    for i in range(2):
        left, right = states[i], states[i + 2]
        for a, b0 in zip(left[1:], right[1:]):
            assert np.array_equal(a, b0)
        assert np.max(abs(left[0] - right[0])) < 2e-12
        if check:
            np.testing.assert_array_equal(logs[i], logs[i + 2])
    if check:
        locked = b.joint(
            m.normalize(e.moments(plan, pred[3]), states[1][0]), b.observe_target(t)
        )
        return logs, states, locked, t.truth[-1]
    return (
        [y - x for x, y in itertools.pairwise(stamps)],
        b.hits(pred[-1] == t.truth[-1]),
        int(np.sum(pred[-1] != states[1][-1])),
        int(np.sum(pred[1] != states[1][1])),
    )


def trial(seed, k, model, n=128):
    err = 0.0
    for arm in ARMS[:5]:
        logs, states, fixed, truth = exercise(inputs(seed, n, k), model, arm, True)
        if arm == "memory":
            rr, base, ref = logs, states, fixed
        else:
            for left, right in zip(logs, rr):
                for v, w in zip(left, right):
                    np.testing.assert_array_equal(v, w)
            for left, right in zip(states, base):
                np.testing.assert_allclose(left[0], right[0], rtol=0, atol=2e-12)
                for a, b0 in zip(left[1:], right[1:]):
                    np.testing.assert_array_equal(a, b0)
                err = max(err, float(np.max(abs(left[0] - right[0]))))
            np.testing.assert_array_equal(fixed, ref)
    before, after = base[:2]
    return [
        b.hits(before[-1] == truth),
        int((before[1] != after[1]).sum()),
        int((before[-1] != after[-1]).sum()),
        int((ref != after[-1]).sum()),
        err,
    ]


def study(seeds):
    out = []
    for s in seeds:
        model, _ = z.train(s, False)
        out.append([trial(s + j * 100, k, model) for j, k in enumerate(m.CASES)])
    return out


def fit_cost(seed, kind):
    before = u.peak()
    start = now()
    model, _ = z.train(seed, False)
    return {
        "before": before,
        "fit": now() - start,
        "peak": u.peak(),
        "parameters": [
            model.base.params,
            model.base.prior.tolist(),
            model.eps,
            model.weight.tolist(),
        ],
    }


def worker(seed, n, arm):
    before = u.peak()
    start = now()
    p, r, h, w = json.load(sys.stdin)
    p = b.Params(*p)
    pairs = [inputs(seed + 100 * k, n, k) for k in range(1, 9)]
    loaded = now()
    base = m.Model(p, None, e.build(p), np.asarray(r), 1.0)
    lookup = (
        tree.build(y.Model(base, h, None, None))[0].reshape(-1, 3, 2).sum(-1) / b.ALPHA
    )
    model = z.Model(base, lookup, h, np.asarray(w), None)
    prepared = now()
    warm = u.peak()
    rows = [exercise(pair, model, arm) for pair in pairs]
    end = now()
    return {
        "seed": seed,
        "n": n,
        "arm": arm,
        "before": before,
        "warm": warm,
        "peak": u.peak(),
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
    for j, s in enumerate(CPU):
        for n in (128, 1024):
            for i in range(len(ARMS)):
                yield s, n, ARMS[(i + j * 3 + int(n == 1024) * 2) % len(ARMS)]


def measure():
    output = []
    models = {}
    for s, n, arm in schedule():
        key = s, "common"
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
        for parts, (hit_x, hit_y, both), count, k in r["rows"]:
            assert (
                len(parts) == 8
                and min(parts) >= 0
                and 0 <= both <= min(hit_x, hit_y) <= r["n"]
            )
            assert max(hit_x, hit_y) <= r["n"] and hit_x + hit_y - both <= r["n"]
            assert 0 <= count <= 2 * r["n"] and 0 <= k <= r["n"]
        if r["arm"] in ARMS[1:5]:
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
