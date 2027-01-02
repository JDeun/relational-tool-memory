"""Learn an observation-only rank-one update and price information in the first wave."""

import json
import subprocess
import sys
from copy import copy
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_mistclifftern as a
from rtm_repair_memodaydory_fieldashswift import m, peak, s
from rtm_repair_memodaydory_granitepondtern import fresh

SEEDS = range(242101001, 242101005)
CPU = range(242133001, 242133004)
SIZES = (256, 1024)
ARMS = ("memory", "direct", "expanded", "external", "old", "shared", "output")
CONTROLS = a.ARMS + ("shared", "plain", "simple")


def shifted(seed, k):
    return int(fresh(seed - 100 * k, 59).permutation(4)[k // 2]) if k % 2 else 4


def coefficients(st, trained):
    w = st[0]
    pos = st[3][1]
    neg = s.a.h.channel(w._replace(d=-w.d), trained[0], "memory")[1]
    return 0.5 * (pos + neg), 0.5 * (pos - neg)


def trade(st, trained):
    p, q = coefficients(st, trained)
    assert np.all(np.abs(p) + np.abs(q) <= 1 + 1e-12)
    value = s.d.score(st[3], st[1], st[2], trained[1][2].kernel)
    info = np.divide(0.25 * q * q, 1 - p * p, out=np.zeros_like(q), where=np.abs(p) < 1)
    assert info.shape == value.shape
    return value, info


def choose(st, trained, arm, model):
    if arm in ("plain", "simple") or not st[0].d.any():
        return st[-1]
    value, info = trade(st, trained)
    return s.i.m.b.pick(value + model["fee"] * info)


def features(st):
    d = st[0].d
    return np.stack([np.ones_like(d), d, abs(d), abs(st[3][0]), st[1]], axis=1)


def adjust(st, trained, arm, model, state):
    mu, square = state
    if arm in ("simple", "shared") or not st[0].d.any():
        return np.full_like(st[0].d, mu)
    key = np.array([mu, square - 0.5])
    u, v = map(np.asarray, (model["u"], model["v"]))
    phi = features(st)
    if arm in ("direct", "external", "expanded"):
        extra = phi @ (np.outer(v, u) @ key)
    else:
        extra = (phi @ v) * (u @ key)
    return np.clip(mu + extra, -1.0, 1.0)


def setup(seed, k, trained, settings):
    job = a.a.environment(seed, k, 256, shifted)
    st = s.start(job, trained)
    fee, fail = m.prices(seed, 256)
    safe = a.a.fast.certificate(st[1], m.table(seed, k)[0])
    early = a.a.gate.decide(st, safe, fee, fail, settings[k][1]) & a.a.t.active(
        st[1], job.size
    )
    return job, st, early


def tune(seed, trained, settings):
    cost = gain = 0.0
    n = 0
    for k in range(8):
        _, st, early = setup(seed + 60 + 100 * k, k, trained, settings)
        value, info = trade(st, trained)
        cols = np.flatnonzero(early & (np.arange(len(early)) // 2 % 2 == 0))
        best = st[-1][cols]
        alt = s.i.m.b.pick(info)[cols]
        cost += np.sum(value[best, cols] - value[alt, cols])
        gain += np.sum(info[alt, cols] - info[best, cols])
        n += len(cols)
    return float(np.clip((cost / n + 0.0001) / (gain / n + 0.0001), 0.02, 1.0))


def sample(seed, k, trained, settings, fee):
    job, st, early = setup(seed, k, trained, settings)
    prefix = np.arange(len(early)) // 2 % 2 == 0
    first = np.where(early & prefix, choose(st, trained, "memory", {"fee": fee}), 3)
    reply = copy(job).ask(first)
    log = a.likelihood(st, trained, first, reply, False)
    mu, square = a.posterior(log.sum(0))
    w, prob, prior, _, _ = st
    rows = s.a.h.channel(w._replace(d=w.d * mu), trained[0], "memory")
    loc = s.i.m.b.pick(s.d.score(rows, prob, prior, trained[1][2].kernel))
    second = np.where(early & ~prefix, loc, 3)
    ix = np.flatnonzero(second < 3)
    y = job.ask(second)[ix]
    p, q = (v[second[ix], ix] for v in coefficients(st, trained))
    x = features(st)[ix]
    key = np.broadcast_to([mu, square - 0.5], (len(ix), 2))
    return int((first < 3).sum()), key, x, p, q, y


def fit_direction(data, fee):
    front = sum(r[0] for r in data)
    key, x, p, q, y = [
        np.concatenate(v) for v in zip(*(r[1:] for r in data), strict=True)
    ]
    residual = y - p - q * key[:, 0]
    best = None
    for j in range(16):
        angle = np.pi * j / 16
        u = np.array([np.cos(angle), np.sin(angle)])
        design = x * (q * (key @ u))[:, None]
        v = np.linalg.solve(
            design.T @ design + 2 * np.eye(x.shape[1]), design.T @ residual
        )
        error = residual - design @ v
        loss = error @ error + 2 * (v @ v)
        if best is None or loss < best[0] - 1e-12:
            best = loss, j, u, v
    _, j, u, v = best
    fitted = np.clip(key[:, 0] + (key @ u) * (x @ v), -1, 1)
    report = [
        round(fee, 10),
        j,
        front,
        len(y),
        round(float(np.mean(residual**2)), 10),
        round(float(np.mean((y - p - q * fitted) ** 2)), 10),
    ]
    return {
        "u": u.round(12).tolist(),
        "v": v.round(12).tolist(),
        "fee": round(fee, 12),
        "report": report,
    }


def train(seed):
    start = now()
    base = a.train(seed)
    trained, settings, _ = a.unpack(base["params"])
    fee = round(tune(seed, trained, settings), 12)
    data = [
        sample(seed + off + 100 * k, k, trained, settings, fee)
        for off in (65, 80)
        for k in range(8)
    ]
    model = fit_direction(data, fee)
    base.update(params=[base["params"], model], fit=now() - start, peak=peak())
    return base


def unpack(params):
    return (*a.unpack(params[0]), params[1])


def episode(seed, k, n, trained, settings, policy, model, arm, *args, **kwargs):
    return a.episode(
        seed,
        k,
        n,
        trained,
        settings,
        policy,
        arm,
        *args,
        model=model,
        choose=choose,
        adapt=adjust,
        assign=shifted,
        **kwargs,
    )


def trial(seed, k, n, model):
    return a.trial(seed, k, n, model, CONTROLS, episode, shifted)


def batch(seed):
    fit = train(seed)
    model = unpack(fit["params"])
    data = [trial(seed + 100 * k, k, 256, model) for k in range(8)]
    return [data, fit["quality"], fit["params"][-1]]


def study(seeds):
    return [batch(s) for s in seeds]


def worker(seed, n, arm):
    before = peak()
    start = now()
    model = unpack(json.load(sys.stdin))
    prepared = now()
    rows = []
    diag = []
    for k in range(8):
        clock = []
        rows.append(episode(seed + 100 * k, k, n, *model, arm, trace=clock))
        diag.append(clock)
    end = now()
    return {
        "seed": seed,
        "n": n,
        "arm": arm,
        "before": before,
        "peak": peak(),
        "total": end - start,
        "prepare": prepared - start,
        "rows": rows,
        "diag": diag,
    }


def child(*args, data=None):
    return json.loads(
        subprocess.check_output(
            [sys.executable, __file__, *map(str, args)], input=json.dumps(data).encode()
        )
    )


def schedule():
    for j, seed in enumerate(CPU):
        for pos, n in enumerate(SIZES):
            for i in range(len(ARMS)):
                yield seed, n, ARMS[(i + 2 * j + pos) % len(ARMS)]


def measure():
    trained = {}
    out = []
    for seed, n, arm in schedule():
        if seed not in trained:
            trained[seed] = child("train", seed)
        model = trained[seed]
        r = child("worker", seed, n, arm, data=model["params"])
        r["training"] = {k: v for k, v in model.items() if k != "params"}
        out.append(r)
    verify(out)
    return out


def verify(rows):
    assert [(r["seed"], r["n"], r["arm"]) for r in rows] == list(schedule())
    for r in rows:
        assert len(r["rows"]) == len(r["diag"]) == 8
        assert r["total"] >= r["prepare"] + sum(sum(t) for _, t in r["rows"])
        assert r["peak"] >= r["before"] > 0 and r["prepare"] > 0
        t = r["training"]
        assert t["peak"] >= t["before"] > 0 and t["fit"] >= t["setup"] > 0
        assert len(t["quality"]) == 16
        for (it, parts), info in zip(r["rows"], r["diag"], strict=True):
            assert (
                len(parts) == 9
                and min(parts) > 0
                and len(info) == 16
                and sum(info[7:10]) <= parts[3]
                and info[10] <= parts[2]
            )
            assert (
                info[11] <= info[12] <= info[13]
                and info[15] <= info[14] <= 2 * info[15]
            )
            assert (
                info[1] <= info[0] <= parts[3]
                and info[2] <= parts[1]
                and min(info) >= 0
            )
            assert info[5] <= info[6] == 24 * it[1][4]
            if r["arm"] == "expanded":
                assert info[5] == info[6]
            assert len(it[0]) == 64 and len(it[1]) == 13 and it[1][-1] == 384
            assert (
                it[1][4] <= r["n"]
                and it[1][5] <= it[1][4]
                and it[1][0] + it[1][1] <= 2 * r["n"]
            )
            assert it[7][0] >= it[7][1]
            assert [sum(z[j] for z in it[6]) for j in range(4)] == [
                2 * r["n"],
                sum(it[2][:2]),
                sum(it[4][:2]),
                sum(it[5][:2]),
            ]
            assert [right - left for left, right in zip(it[2], it[3], strict=True)] == [
                plus - minus for plus, minus in zip(it[4], it[5], strict=True)
            ]
    for seed in CPU:
        for n in SIZES:
            bundle = [r for r in rows if (r["n"], r["seed"]) == (n, seed)]
            assert len(bundle) == len(ARMS)
            for i in range(8):
                result = {r["arm"]: r["rows"][i][0] for r in bundle}
                for key in ("direct", "expanded", "external"):
                    assert result["memory"] == result[key]
                for arm, item in result.items():
                    if arm == "old":
                        assert item[1][:8] == result["memory"][1][:8]
                    assert item[1][:6] == result["memory"][1][:6]
                    assert item[1][11:] == result["memory"][1][11:]


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        out = study(SEEDS)
    elif args[0] == "train":
        out = train(int(args[1]))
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
