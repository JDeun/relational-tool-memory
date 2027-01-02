"""Fused prediction operators and posterior odds of sharing a transition."""

import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_dawnmarshrail as d
from rtm_repair_memodaydory_dawnmarshrail import (
    STEPS,
    Tool,
    answer,
    bits,
    c,
    hits,
    peak,
)

SEEDS = range(150901001, 150901005)
CPU = range(150921001, 150921004)
ARMS = ("dense", "memory", "external", "local", "soft")


def build(p, dense=False):
    kernels = np.zeros((7, 6, 6))
    for j in range(3):
        kernels[:, 2 * j : 2 * j + 2, 2 * j : 2 * j + 2] = c.kernel(p)[:, j]
    projection = np.concatenate(
        [
            np.repeat(np.eye(3), 2, axis=0),
            np.repeat(np.eye(3), 2, axis=0) * np.tile(p[:2], 3)[:, None],
        ],
        axis=1,
    )
    last = kernels @ projection
    # Sum mass and first moment separately for each response to an active probe.
    utility = (
        last.reshape(7, 6, 2, 3).sum(-1)[3:].transpose(1, 0, 2).reshape(6, 8).copy()
    )
    advance = kernels.transpose(1, 0, 2).reshape(6, 42).copy()
    state = np.repeat(np.array(c.MIX)[None, :] / 2, 2, axis=1)
    gains = []
    for i in range(STEPS):
        v = (state @ utility).reshape(-1, 4, 2)
        a = v[:, :2, 0]
        b = v[:, 2:, 0]
        g = a * b / (a + b) ** 2 * (v[:, :2, 1] / a - v[:, 2:, 1] / b) ** 2
        gains.append(np.column_stack([g, np.zeros(len(g))]))
        if i + 1 < STEPS:
            state = (state @ advance).reshape(-1, 6)
            state /= state.sum(axis=1, keepdims=True)
    if dense:
        state = (state @ last.transpose(1, 0, 2).reshape(6, 42)).reshape(-1, 6)
    return c.Plan(tuple(gains), state, last)


def moments(plan, x, dense=False):
    if dense:
        t = plan.read[x]
    else:
        t = np.einsum("...i,...ij->...j", plan.read[x // 7], plan.latest[x % 7])
    # Both representations have the same six unnormalized output channels.
    return t / t[..., :3].sum(axis=-1, keepdims=True)


def read(v, arm):
    q, f = v[..., :3], v[..., 3:]
    if arm == "local":
        return f.sum(-1)
    relative = q[:, ::-1] / np.array(c.MIX)
    mass = (q[:, 0] * relative[:, 0]).sum(axis=-1, keepdims=True)
    weighted = (f * relative).sum(-1)
    if arm == "soft":
        return (weighted + f.sum(-1)) / (mass + 1.0)
    return weighted / mass


def trial(s, case, p, dense, small, old, cache, n=4096):
    t = Tool(np.random.default_rng(s), (n, 2), case, STEPS)
    log, x = c.execute(t, small)
    for plan in [dense, old]:
        check, i = c.execute(t, plan)
        assert c.changes(log, check) == 0
        np.testing.assert_array_equal(x, i)
    assert t.calls == 3 * n * STEPS
    a, b = t.read(STEPS)
    v = moments(small, x)
    pred = {k: answer(read(v, k), a, b) for k in ("local", "memory", "soft")}
    pred["external"] = answer(d.full(log, p), a, b)
    pred["dense"] = answer(read(moments(dense, x, True), "dense"), a, b)
    for k in ("external", "dense"):
        np.testing.assert_allclose(pred[k], pred["memory"], rtol=0, atol=2.0e-13)
        np.testing.assert_array_equal(bits(pred[k]), bits(pred["memory"]))
    logs = log
    for i in range(3):
        logs = d.replace_first(logs)
        z = c.address(logs)
        if i == 1:
            np.testing.assert_array_equal(x, z)
        np.testing.assert_allclose(
            d.predict(cache, z), read(moments(small, z), "memory"), rtol=0, atol=2.0e-13
        )
    truth = t.truth[STEPS]
    good = bits(pred["soft"]) == truth
    parts = d.strata(t)
    return {
        "scores": {k: d.evaluate(q, truth, good, parts) for k, q in pred.items()},
        "calls": t.calls,
        "edit": [n],
    }


def study(seeds):
    out = []
    for s in seeds:
        p, _ = d.train(s, False)
        old = c.compile_bank(p)
        dense = build(p, True)
        small = build(p)
        cache = d.table(p)
        x = np.arange(7**6)
        for plan in (dense, small):
            for g, h in zip(plan.gain, old.gain):
                np.testing.assert_allclose(g, h, rtol=0, atol=2.0e-13)
            v = moments(plan, x, plan is dense)
            np.testing.assert_allclose(v[:, :3], cache[0], rtol=0, atol=2.0e-13)
            np.testing.assert_allclose(
                v[:, 3:], cache[0] * cache[1], rtol=0, atol=2.0e-13
            )
        out.append(
            {
                "parameters": p,
                "rows": [
                    trial(s + 100 * j, case, p, dense, small, old, cache)
                    for j, case in enumerate(d.CASES2)
                ],
            }
        )
    return out


def serve(t, plan, arm):
    mark = now()
    n = len(t.coins[0])
    x = np.zeros((n, 2), np.int32)
    log = []
    clocks = [0, 0]
    for i in range(STEPS):
        which = c.choose(
            plan.gain[i], x, c.symbol(*t.read(i)), t.coins[i][:, 0], "best"
        )
        stamp = now()
        clocks[0] += stamp - mark
        rec = c.step(t, i, which)
        log.append(rec)
        x = 7 * x + rec.digit
        mark = now()
        clocks[1] += mark - stamp
    log = tuple(log)
    a, b = t.read(STEPS)

    def evaluate(z):
        return answer(read(moments(plan, z, arm == "dense"), arm), a, b)

    q = evaluate(x)
    stamp = now()
    clocks.append(stamp - mark)
    traces = []
    for _ in range(3):
        log = d.replace_first(log)
        z = c.address(log)
        pred = evaluate(z)
        end = now()
        clocks.append(end - stamp)
        stamp = end
        traces.append((z, pred))
    assert np.array_equal(x, traces[1][0]) and np.array_equal(q, traces[1][1])
    assert np.array_equal(traces[0][0], traces[2][0]) and np.array_equal(
        traces[0][1], traces[2][1]
    )
    assert t.calls == n * STEPS
    return (
        clocks,
        hits(bits(q) == t.truth[STEPS]),
        int((bits(q) != bits(traces[0][1])).sum()),
        int(sum(r.selected.sum() for r in log)),
    )


def worker(seed, n, arm):
    before = peak()
    start = now()
    p = d.Params(*json.load(sys.stdin)[0])
    streams = [
        Tool(
            np.random.default_rng(seed + 100 * (i + 1)), (n, 2), d.CASES2[i % 6], STEPS
        )
        for i in range(8)
    ]
    loaded = now()
    plan = build(p, arm == "dense")
    prepared = now()
    warm = peak()
    records = [serve(t, plan, arm) for t in streams]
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
        key = s, arm == "adapter"
        if key not in models:
            models[key] = child("train", s, int(key[1]))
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
        for parts, (x, y, b), count, k in r["rows"]:
            assert len(parts) == 6 and min(parts) > 0 and 0 <= b <= min(x, y) <= r["n"]
            assert max(x, y) <= r["n"] and x + y - b <= r["n"]
            assert 0 <= count <= 2 * r["n"] and 0 <= k <= r["n"] * STEPS
        if r["arm"] in ("external", "dense"):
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
        out = d.fit_cost(int(args[1]), bool(int(args[2])))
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
