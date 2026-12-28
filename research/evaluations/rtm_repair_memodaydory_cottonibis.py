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
import rtm_repair_memodaydory_blackcrane as old
import rtm_repair_memodaydory_opaltern as route
import rtm_repair_memodaydory_rustmartin as a
import torch

learn = route.learn
gen = learn.gen
m = route.m
f = m.f
b, w, z, l, r = f.t.b, f.w, gen.z, f.l, learn
SEEDS = range(108101001, 108101004)
ARMS = (
    "memory",
    "adapter",
    "single",
    "full",
    "raw",
    "no_feedback",
    "external",
    "remove",
    "restart",
)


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


def forward(base, x, signal, net, task, event, mode):
    score = []

    def core(*args):
        args = l.prepare(*args)
        if mode == "full":
            s, _, prefix = m.f.prefix(args)
            live = s.clone()
            val = live.view(len(s), 12, 2)
            val[:, :11, 0] = b.vec(signal)
            density = route.full(val[:, :11, 0].numpy())
            delta = live - s
            q, k, v, _, beta = args
            for n in range(3):
                key = k[:, 7, n]
                change = v[:, 7, n] - w.project(live, key)
                step = beta[:, 7, n, :, None] * (change + w.project(delta, key))
                live = live + w.outer(key, step)
            last = w.read(live, q[:, 7]) - w.read(delta, q[:, 7])
            last = torch.where((k != 0).any(dim=(1, 2, 4))[..., None], last, 0.0)
            reads = torch.stack([*prefix, last], 1)
            score.append((None, None, density / 16))
        else:
            path = old if mode == "restart" else route
            reads, j, ctx, _, _ = path.circuit(args, signal, net, task, event)
            score.append((j, ctx, None))
        return reads

    return w.Dory(base.c, base.w, core).layer(x, 2), score[0]


def arm_step(arm, model, net, rho, kernel, wires, env, rng, maps):
    base, head, D, params = model
    t0 = now()
    past, g = gen.history(rng, wires, env[0])
    ledger = [(past, g)]
    t1 = now()
    initial = gen.prior(net, kernel, past, g)
    state = learn.reset(initial, 22 if arm == "single" else 35)
    pair = params["single" if arm == "single" else "pair"]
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
        weights = learn.prior(state, first, pair)
        seen_time = now()
        h = base.layer(x, 0)
        x1 = base.layer(h, 1)
        cue = (
            (h[:, -1] @ D).sign().numpy()
            if arm not in ("raw", "single", "remove")
            else obs
        )
        ctx = None
        if arm in ("memory", "full", "restart"):
            output, (j, ctx, p) = forward(
                base, x1, gen.signed(weights, rho, cue), net, dev.task, event, arm
            )
        else:
            output = base.layer(x1, 2)
            if arm == "external":
                j, ctx = route.intervene(
                    net, dev.task, event, gen.signed(weights, rho, cue)
                )
            elif arm == "no_feedback":
                p = route.full(gen.signed(weights, rho, cue)) / 16
            elif arm == "adapter":
                p = gen.fit.t.tree(weights @ maps, cue)
            elif arm == "remove":
                p = np.full((len(obs), 16), 1 / 16)
            else:
                assert arm in ("raw", "single")
                p = np.take_along_axis(
                    weights @ maps, 15 ^ b.f.index(obs)[:, None] ^ np.arange(16), 1
                )
        general = (output[:, -1] @ head).sign()
        if ctx is None:
            post = b.d.norm(b.e.posterior(net, event)[1] * p[:, b.d.U])
            j = b.t.choose(event, a.contraction(post, dev.task, net, event, False)[0])
        t2 = now()
        log = z.execute(dev, event, j)
        ledger.append((log, obs))
        truth, side, seen = b.c.query(dev, dev.task)
        t3 = now()
        if ctx is None:
            value = b.decode(net, log, p).round(12)
        else:
            value = (old if arm == "restart" else route).finish(
                net, dev.task, log, ctx
            )[0]
        pred = b.c.infer(b.c.take(value, dev.task), side, seen)
        t4 = now()
        state, _ = learn.update(state, gen.evidence(net, kernel, log, obs), pair)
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

    gc.callbacks.append(collect)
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
                for k in ("external", "full", "restart", "no_feedback")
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
