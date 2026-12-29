"""Share a transition hypothesis while retaining target-local hidden states."""

import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_juniperplover as c
from rtm_repair_memodaydory_pearlcoot import (
    CASES,
    SIZE,
    STEPS,
    estimate,
    evaluate,
    index,
    observe,
    strata,
)
from rtm_repair_memodaydory_rimeheron import Params, Tool, answer, bits, hits

SEEDS = range(150701001, 150701005)
CASES2 = (*CASES, Params(delta=np.array([0.05, 0.85])))
ARMS = ("memory", "external", "local", "persistent", "agree", "adapter", "removed")
CPU = range(150721001, 150721004)


def table(p):
    # Same prefix alphabet as the intervention plan. Store its rule probabilities
    # and rule-conditional prediction for each target, never the other target's state.
    state = np.array(c.MIX)[None, :, None] * np.full((1, 3, 2), 0.5)
    k = c.kernel(p)
    for _ in range(STEPS):
        state = np.stack(
            [c.transition(state, i, k)[0] for i in range(7)], axis=1
        ).reshape(-1, 3, 2)
    mass = state.sum(-1)
    return mass, (state @ np.asarray(p[:2])) / mass


def combine(pair):
    prob, cond = pair
    mass = prob[:, 0] * prob[:, 1] / np.array(c.MIX)
    mass /= mass.sum(axis=1, keepdims=True)
    return (cond * mass[:, None, :]).sum(-1)


def predict(cache, x):
    return combine((cache[0][x], cache[1][x]))


def full(log, p):
    # Independent forward recursion. One common posterior is updated once per PAIR.
    n = len(log[0].a)
    w = np.full((n, 2, 3), 0.5)
    q = np.tile(c.MIX, (n, 1))
    ds = np.array([p.delta, 0.5, 1 - p.delta])
    for a, b, sel, reply, _ in log:
        ix = np.arange(n), sel
        L = (104.0 - 16 * a) * (a == b)
        T = np.where(a == b, 59.0 - 16 * a, 45.0)
        L[ix] *= np.where(reply != b[ix], 1 - p.error, p.error)
        T[ix] *= np.where(reply == b[ix], 1 - p.error, p.error)
        lo = (1 - w) * (p.low * L + (1 - p.low) * T)[..., None]
        hi = w * (p.high * L + (1 - p.high) * T)[..., None]
        z = lo + hi
        q *= z[:, 0] * z[:, 1]
        q /= q.sum(1, keepdims=True)
        w = ds + (1 - 2 * ds) * hi / z
    return p.low + (p.high - p.low) * np.sum(w * q[:, None, :], axis=-1)


def features(log):
    cols = [np.ones(log[0].a.shape)]
    for a, b, sel, v, _ in log:
        used = sel[:, None] == np.arange(2)
        cols.extend([a, b, a == b, used, used & (v[:, None] != b)])
    return np.column_stack([x.ravel() for x in cols]).astype(float)


def offline(rows, bank, coins):
    # The training campaign queried both targets. Mask to the chosen port.
    x = np.zeros(rows[0].a.shape, dtype=np.int32)
    log = []
    for i, (a, b, s, v) in enumerate(rows):
        d = c.symbol(a, b)
        sel = c.choose(bank.gain[i], x, d, coins[i][:, 0], "best")
        ix = np.arange(len(a)), sel
        r = v[ix]
        d[ix] += np.where(d[ix] == 2, 0, 3 + 2 * (r != b[ix]))
        log.append(c.Entry(a, b, sel, r, d))
        x = 7 * x + d
    return tuple(log)


def train(seed, adapter=True, n=SIZE):
    t = Tool(np.random.default_rng(seed + 10000), (n, 2), CASES[0], STEPS)
    rows = observe(t)
    p = estimate(rows)
    if not adapter:
        return p, None
    log = offline(rows, c.compile_bank(p), t.coins)
    a, b = t.read(STEPS)
    y = t.truth[STEPS] - answer(sum(p[:2]) / 2, a, b)
    z = features(log)
    weights = []
    for j in range(4):
        m = index(a, b) == j
        x = z[m.ravel()]
        weights.append(np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y[m]))
    return p, np.stack(weights)


def residual(p, coef, log, a, b):
    q = answer(sum(p[:2]) / 2, a, b)
    h = features(log) @ coef.T
    return np.clip(q + h[np.arange(q.size), index(a, b).ravel()].reshape(q.shape), 0, 1)


def edit(log, x, cache, p, a, b):
    # Correct the recorded reply of exactly one target, keeping requests fixed.
    n = min(256, len(a))
    sub = tuple(c.Entry(*(v[:n] for v in row)) for row in log)
    first = sub[0]
    digit = c.symbol(first.a, first.b)
    ix = np.arange(n), first.selected
    digit[ix] += np.where(digit[ix] == 2, 0, 3 + 2 * ((~first.reply) != first.b[ix]))
    corrected = (first._replace(digit=digit, reply=~first.reply), *sub[1:])
    target = c.address(corrected)
    original = x[:n]
    for data, key in [(corrected, target), (sub, original), (corrected, target)]:
        np.testing.assert_array_equal(c.address(data), key)
        np.testing.assert_allclose(
            predict(cache, key), full(data, p), atol=2.0e-13, rtol=0
        )
    other = np.arange(n), 1 - first.selected
    np.testing.assert_array_equal(target[other], original[other])
    before, after = [predict(cache, j) for j in (original, target)]
    f, g = [bits(answer(q, a[:n], b[:n])) for q in (before, after)]
    return [
        int(np.sum(abs(after[other] - before[other]) > 1.0e-12)),
        int(np.sum(f[other] != g[other])),
        int(np.sum(f[ix] != g[ix])),
    ]


def trial(seed, case, p, w, bank, cache, n=SIZE):
    t = Tool(np.random.default_rng(seed), (n, 2), case, STEPS)
    log, x = c.execute(t, bank)
    logs, z = c.execute(t, bank, "agree")
    assert t.calls == 2 * n * STEPS
    pi = predict(cache, x)
    direct = full(log, p)
    np.testing.assert_allclose(pi, direct, atol=2.0e-13, rtol=0)
    np.testing.assert_allclose(
        bank.read[x], (cache[0][x] * cache[1][x]).sum(-1), atol=2.0e-13, rtol=0
    )
    a, b = t.read(STEPS)
    views = {
        "memory": pi,
        "external": direct,
        "local": bank.read[x],
        "persistent": cache[1][x, 0],
        "removed": sum(p[:2]) / 2,
        "inverted": p.high + p.low - pi,
        "agree": predict(cache, z),
        "ignored": predict(cache, c.address(log, True)),
    }
    preds = {k: answer(v, a, b) for k, v in views.items()}
    preds["adapter"] = residual(p, w, log, a, b)
    np.testing.assert_array_equal(bits(preds["memory"]), bits(preds["external"]))
    assert all(np.isfinite(v).all() for v in preds.values())
    truth = t.truth[STEPS]
    good = bits(preds["memory"]) == truth
    parts = strata(t)
    return {
        "scores": {k: evaluate(v, truth, good, parts) for k, v in preds.items()},
        "calls": t.calls,
        "requests": c.changes(log, logs),
        "edit": edit(log, x, cache, p, a, b),
    }


def study(seeds):
    out = []
    for s in seeds:
        p, w = train(s)
        bank = c.compile_bank(p)
        cache = table(p)
        out.append(
            {
                "parameters": p,
                "rows": [
                    trial(s + 100 * j, case, p, w, bank, cache)
                    for j, case in enumerate(CASES2)
                ],
            }
        )
    return out


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def replace_first(log):
    first = log[0]
    a, b = first.a, first.b
    digit = c.symbol(a, b)
    ix = np.arange(len(a)), first.selected
    digit[ix] += np.where(digit[ix] == 2, 0, 3 + 2 * ((~first.reply) != b[ix]))
    return (first._replace(digit=digit, reply=~first.reply), *log[1:])


def serve(t, p, w, plan, cache, name):
    mark = now()
    n = len(t.coins[0])
    x = np.zeros((n, 2), np.int32)
    mode = "agree" if name in ("agree", "removed") else "best"
    log = []
    clocks = [0, 0]
    for i in range(STEPS):
        obs = c.symbol(*t.read(i))
        which = c.choose(
            None if plan is None else plan.gain[i], x, obs, t.coins[i][:, 0], mode
        )
        seg = now()
        clocks[0] += seg - mark
        rec = c.step(t, i, which)
        log.append(rec)
        x = 7 * x + rec.digit
        mark = now()
        clocks[1] += mark - seg
    log = tuple(log)
    a, b = t.read(STEPS)

    def read(log, x):
        if name == "adapter":
            return residual(p, w, log, a, b)
        if name == "local":
            rate = plan.read[x]
        elif name == "persistent":
            rate = cache.read[x]
        elif name == "removed":
            rate = sum(p[:2]) / 2
        else:
            rate = predict(cache, x)
        return answer(rate, a, b)

    orig = read(log, x)
    stage = now()
    clocks.append(stage - mark)
    store = log
    traces = []
    for _ in range(3):
        store = replace_first(store)
        idx = c.address(store)
        q = read(store, idx)
        stamp = now()
        clocks.append(stamp - stage)
        traces.append((idx, q))
        stage = now()
    np.testing.assert_array_equal(traces[0][0], traces[2][0])
    np.testing.assert_array_equal(traces[0][1], traces[2][1])
    np.testing.assert_array_equal(x, traces[1][0])
    np.testing.assert_array_equal(orig, traces[1][1])
    assert t.calls == n * STEPS
    return (
        clocks,
        hits(bits(orig) == t.truth[STEPS]),
        int((bits(orig) != bits(traces[0][1])).sum()),
        int(sum(r.selected.sum() for r in log)),
    )


def worker(seed, n, arm):
    before = peak()
    start = now()
    p, w = json.load(sys.stdin)
    p = Params(*p)
    if w is not None:
        w = np.asarray(w)
    streams = [
        Tool(np.random.default_rng(seed + 100 * (j + 1)), (n, 2), CASES2[j % 6], STEPS)
        for j in range(8)
    ]
    loaded = now()
    plan = None if arm in ("agree", "removed") else c.compile_bank(p)
    cache = None
    if arm in ("memory", "external", "agree"):
        cache = table(p)
    if arm == "persistent":
        cache = c.compile_bank(p, c.STICK)
    prepared = now()
    warm = peak()
    records = [serve(t, p, w, plan, cache, arm) for t in streams]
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


def fit_cost(seed, adapter):
    before = peak()
    start = now()
    p, w = train(seed, adapter)
    return {
        "parameters": [p, None if w is None else w.tolist()],
        "fit": now() - start,
        "before": before,
        "peak": peak(),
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
        if r["arm"] == "external":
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
        out = fit_cost(int(args[1]), bool(int(args[2])))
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
