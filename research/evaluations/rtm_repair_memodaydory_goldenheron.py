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
import rtm_repair_memodaydory_silverwagtail as packed
import torch

gate = packed.gate
scratch = gate.old
RATE = 0.185
route, fast, gen = scratch.route, scratch.fast, scratch.gen
learn = gen
m = route.m
f = m.f
b, w, z, l, r = f.t.b, f.w, gen.z, f.l, learn
SEEDS = range(114101001, 114101004)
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
        params = gate.calibrate(system, np.random.default_rng(seed + 30000), RATE)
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


def recover(mode, ctx):
    live, q, _backup, aux = ctx
    if mode == "memory":
        return packed.recover(live, q, aux)
    if mode == "full":
        return gate.mix(gate.read(live, q), aux)
    return route.full(route.recover(live, aux)[0]) / 16


def forward(base, x, signal, net, task, event, mode, eps):
    score = []

    def core(*args):
        args = l.prepare(*args)
        if mode == "fast":
            reads, live, backup = scratch.circuit(args, signal, net, event, eps)
            aux = args
        else:
            pack = packed.pack if mode == "memory" else gate.normalized
            t, aux = pack(net, event, signal, eps)
            reads, live, backup = gate.circuit(args, t)
        ctx = (live, args[0][:, 7], backup, aux)
        score.append((ctx, recover(mode, ctx)))
        return reads

    return w.Dory(base.c, base.w, core).layer(x, 2), score[0]


def arm_step(arm, model, net, rho, kernel, wires, env, rng, maps):
    base, head, D, params = model
    t0 = now()
    past, g = gate.history(rng, wires, env[0], RATE)
    ledger = [(past, g)]
    t1 = now()
    initial = gate.start(net, kernel, past, g, params)
    pair, eps = params["pair"], params["eps"]
    state = gen.reset(initial, 35) if arm == "dense" else fast.init(initial, pair)
    scan = gen.scan if arm == "dense" else fast.scan
    t2 = now()
    clock = [t1 - t0, t2 - t1, 0, 0]
    acts = []
    preds = []
    generals = []
    stats = np.zeros(4, dtype=np.int64)
    for i in range(4):
        t0 = now()
        mode = (env[0], env[1], np.where(np.arange(16) < 8, env[1], env[0]), env[0])[i]
        dev, obs = gate.data.draw(rng, wires, mode, RATE)
        event = gen.start(rng, dev)
        x, y = l.extended(rng, obs, 8)
        t1 = now()
        first = gen.evidence(net, kernel, event, obs)
        weights = scan(state, first, pair, eps)[0]
        seen_time = now()
        h = base.layer(x, 0)
        x1 = base.layer(h, 1)
        cue = (h[:, -1] @ D).sign().numpy() if arm not in ("raw", "dense") else obs
        ctx = None
        if arm in ("memory", "fast", "full"):
            output, (ctx, p) = forward(
                base, x1, gen.signed(weights, rho, cue), net, dev.task, event, arm, eps
            )
        else:
            output = base.layer(x1, 2)
            if arm == "external":
                p = gate.mix(
                    *gate.normalized(net, event, gen.signed(weights, rho, cue), eps)
                )
            elif arm == "no_feedback":
                _, table = gate.normalized(
                    net, event, gen.signed(weights, rho, cue), eps
                )
                p = gate.mix(np.full(len(weights), 1 - eps), table)
            elif arm == "matched":
                p = route.full(gen.signed(weights, rho, cue) * (1 - eps)) / 16
            elif arm == "adapter":
                p = (1 - eps) * gen.fit.t.tree(weights @ maps, cue) + eps / 16
            else:
                assert arm in ("raw", "dense")
                p = (1 - eps) * np.take_along_axis(
                    weights @ maps, 15 ^ b.f.index(obs)[:, None] ^ np.arange(16), 1
                ) + eps / 16
        general = (output[:, -1] @ head).sign()
        post = b.d.norm(b.e.posterior(net, event)[1] * p[:, b.d.U])
        j = b.t.choose(
            event, gen.d0.util.contraction(post, dev.task, net, event, False)[0]
        )
        if ctx is not None:
            del p
        t2 = now()
        log = z.execute(dev, event, j)
        ledger.append((log, obs))
        truth, side, seen = b.c.query(dev, dev.task)
        t3 = now()
        if ctx is not None:
            p = recover(arm, ctx)
        value = b.decode(net, log, p).round(12)
        pred = b.c.infer(b.c.take(value, dev.task), side, seen)
        if arm == "fast":
            restored = scratch.restore(ctx[0], ctx[1], ctx[2])
            del restored
        elif arm in ("memory", "full"):
            gate.replace(ctx[0], ctx[1], ctx[2])
        del ctx
        t4 = now()
        state = scan(state, gen.evidence(net, kernel, log, obs), pair, eps)[1]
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
                mode, model, net, rho, k, w, gate.data.PATHS[idx], rng, maps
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

            assert all(compare(arms[k]) == [0, 0] for k in ("external", "full"))
            assert all(
                np.array_equal(x, y)
                for x, y in zip(arms["dense"][1:], arms["raw"][1:], strict=True)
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
