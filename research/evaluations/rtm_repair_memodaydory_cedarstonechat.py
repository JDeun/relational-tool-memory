"""Use earlier selected interventions to choose later actions within a fixed budget."""

import json
import subprocess
import sys
from copy import copy
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_mistpinejay as a
from rtm_repair_memodaydory_fieldashswift import peak, s, train, unpack
from rtm_repair_memodaydory_granitepondtern import fresh

SEEDS = range(241101001, 241101005)
CPU = range(241133001, 241133004)
SIZES = (256, 1024)
ARMS = ("memory", "direct", "expanded", "external", "old", "hold", "output")
CONTROLS = a.CONTROLS + ("hold", "action", "backward")


def shifted(seed, k):
    return int(fresh(seed - 100 * k, 57).permutation(4)[k // 2]) if k % 2 else 4


def plan(st, trained, first, reply, check=False):
    w, u, p, _rows, loc = st
    evidence = first < 3
    coef, model = trained
    if not np.any(w.d) or not evidence.any():
        return loc
    # All suffix pairs have zero log contribution. Compute the shared mean just once.
    pos, neg = (
        a.m.weights(w._replace(d=w.d * r), coef, first, reply).sum(0)[evidence]
        for r in (1.0, -1.0)
    )
    alpha = (1 + a.GRID) * 0.5
    logs = np.log(alpha * pos[:, None] + (1 - alpha) * neg[:, None]).sum(0)
    weights = np.exp(logs - logs.max())
    scale = (weights @ a.GRID) / weights.sum()
    if check:
        peer, _ = a.moments(w, coef, first, reply, evidence, check=True)
        other = ~np.repeat(evidence.reshape(-1, 2).any(1), 2)
        np.testing.assert_allclose(peer[other], scale, rtol=0, atol=1e-11)
    revised = s.a.h.channel(w._replace(d=w.d * scale), coef, "memory")
    return s.i.m.b.pick(s.d.score(revised, u, p, model[2].kernel))


def waves(job, trained, st, early, arm, check):
    w, u, p, rows, loc = st
    prefix = np.arange(len(loc)) // 2 % 2 == (1 if arm == "backward" else 0)
    use = prefix & early
    if arm in ("old", "hold"):
        ctx, v, wt, _ = a.observe(job, trained, st, early, arm, check)
        return ctx, v, wt, use
    first = np.where(use, loc, 3)
    y1 = copy(job).ask(first)
    second = np.where(early & ~prefix, plan(st, trained, first, y1, check), 3)
    y2 = job.ask(second)
    act = np.minimum(first, second)
    assert not ((first < 3) & (second < 3)).any()
    assert not (y1[~use] != 0).any() and not (y2[prefix] != 0).any()
    y = y1 + y2
    x = job.reveal()
    v = s.view(x, u, p)
    wt = s.a.c.weights(rows, np.minimum(act, 2), y)
    parts = s.a.f.channels(v, trained[1][2])
    return (w, act, y, x, parts), v, wt, use


def trial(seed, k, n, model):
    return a.trial(seed, k, n, model, CONTROLS, waves, shifted)


def episode(*args, **kwargs):
    return a.episode(*args, **kwargs, intake=waves, assign=shifted)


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
