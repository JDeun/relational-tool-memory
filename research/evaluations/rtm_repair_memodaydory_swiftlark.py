"""Deterministic forecasts and a separate fresh-process miniature CPU diagnostic."""

import gc
import json
import resource
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_greyscaup as engine
import torch

trial, world, b = engine.live, engine.task, engine.b
gen = engine.g
RATE = 0.165
SEEDS = range(118501001, 118501004)
ARMS = (
    "memory",
    "adapter",
    "dense",
    "full",
    "raw",
    "no_feedback",
    "external",
    "fast",
    "matched",
)


def train(seed, folder):
    rng = np.random.default_rng(seed)
    base, head, dec = b.i.fit(seed, rng)
    env = np.random.default_rng(seed + 40000)
    net, rho = gen.train(env)
    system = (base, head, dec[0], net, rho, b.f.kernel(rho), gen.links(env))
    with torch.no_grad():
        params, reader = trial.train(
            system, dec[1], np.random.default_rng(seed + 30000), RATE
        )
    (folder / "fit.json").write_text(json.dumps(params, allow_nan=False))
    np.savez(
        folder / "fit.npz",
        **{k: t.numpy() for k, t in base.w.items()},
        head=head.numpy(),
        decoder=dec[0].numpy(),
        second=dec[1].numpy(),
        order=reader[2].numpy(),
    )


def load(seed, folder, arm):
    _, _, base, _ = b.i.j.r.init(seed)
    with np.load(folder / "fit.npz", allow_pickle=False) as data:
        base.w = {k: torch.from_numpy(data[k]) for k in base.w}
        d = torch.from_numpy(data["decoder"]) if arm == "adapter" else None
        D = (
            torch.from_numpy(data["second"])
            if arm not in ("raw", "dense", "adapter")
            else None
        )
        fit = torch.from_numpy(data["order"]) if arm in ("memory", "external") else None
        head = torch.from_numpy(data["head"])
    return base, head, d, json.loads((folder / "fit.json").read_text()), D, fit


def arm_step(arm, system, params, reader, context, env, rng):
    t0 = now()
    past, notes, blocks = engine.draw(rng, system[-1], env, RATE)
    prep = now() - t0
    trace, ledger, clock, _ = engine.chain(
        system, reader, params, past, notes, blocks, context, arm
    )
    clock[0] += prep
    t0 = now()
    edited = notes.copy()
    edited[:40, 0] *= -1
    first = engine.chain(system, reader, params, past, edited, blocks, context, arm)[0]
    restored = engine.chain(system, reader, params, past, notes, blocks, context, arm)[
        0
    ]
    reapplied = engine.chain(
        system, reader, params, past, edited, blocks, context, arm
    )[0]
    clock.append(now() - t0)
    assert (
        len(ledger) == 4
        and engine.same(trace, restored)
        and engine.same(first, reapplied)
    )

    def joint(i):
        return np.concatenate([r[i] for r in trace])

    ok = joint(9)
    stats = [
        int(ok[:, :, 0].sum()),
        int(ok[:, :, 1].sum()),
        int(ok.all(-1).sum()),
        int(joint(10).sum()),
    ]
    return stats, joint(5), joint(7), [sum(clock), *clock], joint(8)


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def order(seed, arm):
    offset = 4 * (seed % 1000 - 1)
    return [(i + offset) % 12 for i in range(12)]


@torch.no_grad()
def run(seed, folder, arm):
    torch.set_num_threads(1)
    model = load(seed, folder, arm)
    rng = np.random.default_rng(seed + 40000)
    net, rho = gen.train(rng)
    k, w = b.f.kernel(rho), gen.links(rng)
    path = order(seed, arm)
    mode = arm
    before = peak()
    start = now()
    system = (model[0], model[1], model[2], net, rho, k, w)
    maps = (
        trial.gate.layout(*model[:2])
        if arm in ("memory", "external", "matched", "raw")
        else None
    )
    reader = model[4], maps, model[5]
    context = engine.session(system, reader, arm)
    prep = now() - start
    times = []
    scores = []
    acts = []
    preds = []
    generals = []
    trace = []
    path_ns = []

    def collect(phase, info):
        trace.append([now(), phase, info["generation"]])

    gc.callbacks.append(collect)
    wall = now()
    try:
        for idx in path:
            rng = np.random.default_rng(seed + 60000 + idx)
            t0 = now()
            s, j, p, t, general = arm_step(
                mode, system, model[3], reader, context, world.paths(True)[idx], rng
            )
            t1 = now()
            path_ns.append([t0, t1])
            scores.append(s)
            generals.append(general)
            times.append(t)
            acts.append(j)
            preds.append(p)
        wall = now() - wall
    finally:
        gc.callbacks.remove(collect)
    after = peak()
    times[0][0] += prep
    times[0][1] += prep
    a = np.asarray(times)
    total = int(a[:, 0].sum())
    res = {
        "seed": seed,
        "params": model[3],
        "arm": arm,
        "ns": times,
        "initial": before,
        "peak": after,
        "extra": after - before,
        "total": total,
        "median": float(np.median(a[:, 0])),
        "p95": float(np.quantile(a[:, 0], 0.95)),
        "per_hit": total / sum(t[2] for t in scores),
        "scores": scores,
        "trace": trace,
        "path_ns": path_ns,
        "order": path,
        "wall": wall,
        "prep": prep,
    }
    return res, np.array(acts), np.array(preds), np.array(generals)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    out = []
    for seed in seeds:
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            train(seed, folder)
            arms = {k: run(seed, folder, k) for k in ARMS}

            def compare(v, arms=arms):
                return [
                    int((v[1] != arms["memory"][1]).sum()),
                    int((v[2] != arms["memory"][2]).any(-1).sum()),
                ]

            assert all(
                compare(arms[k]) == [0, 0]
                for k in ("external", "full", "fast", "matched")
            )
            assert all(np.array_equal(a[3], arms["memory"][3]) for a in arms.values())
            assert all(
                [s[3] for s in value[0]["scores"]]
                == [s[3] for s in arms["raw"][0]["scores"]]
                for value in arms.values()
            )
            out.append(
                {
                    "seed": seed,
                    "params": json.loads((folder / "fit.json").read_text()),
                    "scores": {k: y[0]["scores"] for k, y in arms.items()},
                    "changes": {k: compare(y) for k, y in arms.items()},
                }
            )
    return out


def measure():
    if sys.platform != "darwin":
        raise ValueError("RSS in this protocol is in bytes on Darwin")
    torch.set_num_threads(1)
    out = []
    for j, seed in enumerate(SEEDS):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            train(seed, folder)
            for arm in ARMS[3 * j :] + ARMS[: 3 * j]:
                data = subprocess.check_output(
                    [sys.executable, __file__, "worker", str(seed), str(folder), arm],
                    text=True,
                )
                out.append(json.loads(data))
    return out


def validate(rows, ref):
    assert len(rows) == 27 and len(ref) == 3
    for j, r in enumerate(rows):
        i, pos = divmod(j, 9)
        trial = ref[i]
        arm = (ARMS[3 * i :] + ARMS[: 3 * i])[pos]
        assert r["arm"] == arm and r["seed"] == trial["seed"]
        assert r["params"] == trial["params"]
        mode = arm
        path = order(r["seed"], arm)
        assert path == r["order"]
        refpath = order(r["seed"], mode)
        assert r["scores"] == [
            trial["scores"][mode][refpath.index(idx)] for idx in path
        ]
        assert len(r["path_ns"]) == 12 and r["wall"] + r["prep"] >= r["total"]
        for start, stop in zip(r["trace"][::2], r["trace"][1::2], strict=True):
            assert (
                start[1] == "start"
                and stop[1] == "stop"
                and start[2] == stop[2]
                and stop[0] >= start[0]
            )
        assert r["peak"] - r["initial"] == r["extra"] >= 0
        assert len(r["ns"]) == 12 and all(
            row[0] == sum(row[1:]) and len(row) == 6 and min(row) > 0 for row in r["ns"]
        )
        assert sum(row[0] for row in r["ns"]) == r["total"]
        ns = np.array(r["ns"])[:, 0]
        assert r["median"] == np.median(ns) and r["p95"] == np.quantile(ns, 0.95)
        assert r["per_hit"] == r["total"] / sum(s[2] for s in r["scores"])
    return "verified"


if __name__ == "__main__":
    if len(sys.argv) == 1:
        out = study()
    elif sys.argv[1] == "worker":
        out = run(int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])[0]
    elif sys.argv[1] == "verify":
        out = validate(*[json.loads(Path(p).read_text()) for p in sys.argv[2:]])
    elif sys.argv[1] == "measure":
        out = measure()
    else:
        raise ValueError("unknown mode")
    print(json.dumps(out, sort_keys=True, allow_nan=False))
