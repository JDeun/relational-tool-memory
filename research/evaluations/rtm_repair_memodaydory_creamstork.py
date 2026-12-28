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
import rtm_repair_memodaydory_rustmartin as a
import rtm_repair_memodaydory_tealrail as learn
import torch

gen = learn.gen
m = learn.m
f = m.f
b, w, z, l, r = f.t.b, f.w, gen.z, f.l, gen.fit.pool
SEEDS = range(102701001, 102701004)
ARMS = (
    "memory",
    "adapter",
    "calibrated",
    "pool",
    "raw",
    "no_feedback",
    "external",
    "tree",
    "eleven",
)
DIAG = ("original", "rotated", "paused")


def train(seed, folder):
    rng = np.random.default_rng(seed)
    base, head, dec = b.i.fit(seed, rng)
    env = np.random.default_rng(seed + 40000)
    net, rho = gen.train(env)
    system = (base, head, dec[0], net, rho, b.f.kernel(rho), gen.links(env))
    with torch.no_grad():
        params = learn.calibrate(system, np.random.default_rng(seed + 30000))
    (folder / "fit.json").write_text(json.dumps(params, allow_nan=False))
    np.savez(
        folder / "fit.npz",
        **{k: t.numpy() for k, t in base.w.items()},
        head=head.numpy(),
        decoder=dec[0].numpy(),
    )


def load(seed, folder, arm):
    _, _, base, _ = b.i.j.r.init(seed)
    with np.load(folder / "fit.npz", allow_pickle=False) as data:
        base.w = {k: torch.from_numpy(data[k]) for k in base.w}
        d = torch.from_numpy(data["decoder"])
        head = torch.from_numpy(data["head"])
    return base, head, d, json.loads((folder / "fit.json").read_text())


def forward(base, x, rel, lam, direct):
    score = []

    def core(*args):
        reads, out = m.circuit(l.prepare(*args), rel, lam, direct)
        score.append(out.numpy())
        return reads

    return w.Dory(base.c, base.w, core).layer(x, 2), score[0]


def arm_step(arm, model, net, rho, kernel, wires, env, rng, maps):
    base, head, D, params = model
    t0 = now()
    old, g = gen.history(rng, wires, env[0])
    ledger = [(old, g)]
    t1 = now()
    initial = gen.prior(net, kernel, old, g)
    state = initial
    anchor = learn.anchor(initial)
    t2 = now()
    clock = [t1 - t0, t2 - t1, 0, 0]
    acts = []
    preds = []
    generals = []
    stats = np.zeros(4, dtype=np.int64)
    for i in range(4):
        t0 = now()
        mode = (env[0], env[1], np.where(np.arange(16) < 8, env[1], env[0]), env[0])[i]
        dev, obs = gen.draw(rng, 16, wires, mode)
        event = gen.start(rng, dev)
        x, y = l.extended(rng, obs, 8)
        t1 = now()
        first = gen.evidence(net, kernel, event, obs)
        weights = r.priors("group", state, initial, first, anchor)
        seen_time = now()
        h = base.layer(x, 0)
        x1 = base.layer(h, 1)
        cue = (
            (h[:, -1] @ D).sign().numpy()
            if arm not in ("raw", "calibrated", "eleven")
            else obs
        )
        if arm in ("memory", "pool", "external", "no_feedback"):
            feat = m.features(weights, rho)
            val, gain = learn.encode(
                feat, params["pool" if arm == "pool" else "memory"]
            )
            if arm == "no_feedback":
                output = base.layer(x1, 2)
                val = val.numpy()
            else:
                output, val = forward(base, x1, val, gain, arm == "external")
            p = m.read(val, cue)
        else:
            output = base.layer(x1, 2)
            if arm == "eleven":
                p = m.read(m.features(weights, rho, 11), obs)
            elif arm in ("adapter", "tree"):
                p = gen.fit.t.tree(weights @ maps, cue)
                if arm == "tree":
                    p = gen.fit.scaled(p, params["tree"])
            else:
                assert arm in ("raw", "calibrated")
                p = np.take_along_axis(
                    weights @ maps, 15 ^ b.f.index(obs)[:, None] ^ np.arange(16), 1
                )
                if arm == "calibrated":
                    p = gen.fit.scaled(p, params["tab"])
        general = (output[:, -1] @ head).sign()
        post = b.d.norm(b.e.posterior(net, event)[1] * p[:, b.d.U])
        j = b.t.choose(event, a.contraction(post, dev.task, net, event, False)[0])
        t2 = now()
        log = z.execute(dev, event, j)
        ledger.append((log, obs))
        truth, side, seen = b.c.query(dev, dev.task)
        t3 = now()
        value = b.decode(net, log, p).round(12)
        pred = b.c.infer(b.c.take(value, dev.task), side, seen)
        t4 = now()
        state = r.settle("group", state, gen.evidence(net, kernel, log, obs), anchor)
        t5 = now()
        clock[0] += t1 - t0 + t3 - t2
        clock[1] += t5 - t4 + seen_time - t1
        clock[2] += t2 - seen_time
        clock[3] += t4 - t3
        ok = truth == pred
        stats += [
            int(ok[:, :, 0].sum()),
            int(ok[:, :, 1].sum()),
            int(ok.all(-1).sum()),
            int((general == y).sum()),
        ]
        acts.append(j)
        preds.append(pred)
        generals.append(general.numpy())
    assert len(ledger) == 5
    return (
        stats.tolist(),
        np.concatenate(acts),
        np.concatenate(preds),
        [sum(clock), *clock],
        np.concatenate(generals),
    )


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def order(seed, arm):
    offset = 0 if arm == "original" else 4 * (seed % 1000 - 1)
    return [(i + offset) % 12 for i in range(12)]


@torch.no_grad()
def run(seed, folder, arm):
    torch.set_num_threads(1)
    model = load(seed, folder, arm)
    rng = np.random.default_rng(seed + 40000)
    net, rho = gen.train(rng)
    k, w = b.f.kernel(rho), gen.links(rng)
    path = order(seed, arm)
    mode = "memory" if arm in DIAG else arm
    before = peak()
    start = now()
    maps = gen.P @ k[15].T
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

    if arm in DIAG:
        gc.callbacks.append(collect)
    if arm == "paused":
        gc.disable()
    wall = now()
    try:
        for idx in path:
            rng = np.random.default_rng(seed + 60000 + idx)
            t0 = now()
            s, j, p, t, general = arm_step(
                mode, model, net, rho, k, w, gen.PATHS[idx], rng, maps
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
        if arm == "paused":
            gc.enable()
        if arm in DIAG:
            gc.callbacks.remove(collect)
    after = peak()
    deferred = 0
    if arm == "paused":
        t0 = now()
        gc.collect()
        deferred = now() - t0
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
        "deferred": deferred,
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

            assert compare(arms["external"]) == [0, 0]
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
            for arm in ARMS[3 * j :] + ARMS[: 3 * j] + DIAG:
                data = subprocess.check_output(
                    [sys.executable, __file__, "worker", str(seed), str(folder), arm],
                    text=True,
                )
                out.append(json.loads(data))
    return out


def validate(rows, ref):
    assert len(rows) == 36 and len(ref) == 3
    for j, r in enumerate(rows):
        i, pos = divmod(j, 12)
        trial = ref[i]
        arm = (ARMS[3 * i :] + ARMS[: 3 * i] + DIAG)[pos]
        assert r["arm"] == arm and r["seed"] == trial["seed"]
        assert r["params"] == trial["params"]
        mode = "memory" if arm in DIAG else arm
        path = order(r["seed"], arm)
        assert path == r["order"]
        refpath = order(r["seed"], mode)
        assert r["scores"] == [
            trial["scores"][mode][refpath.index(idx)] for idx in path
        ]
        assert len(r["path_ns"]) == 12 and r["wall"] + r["prep"] >= r["total"]
        assert (r["deferred"] > 0) == (arm == "paused")
        if arm in ARMS or arm == "paused":
            assert not r["trace"]
        assert r["peak"] - r["initial"] == r["extra"] >= 0
        assert len(r["ns"]) == 12 and all(
            row[0] == sum(row[1:]) and min(row) > 0 for row in r["ns"]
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
