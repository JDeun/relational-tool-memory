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
import rtm_repair_memodaydory_seaoriel as trial
import torch

gate, gen, keys, fast, control, world = (
    trial.layer,
    trial.g,
    trial.mid.keys,
    trial.fast,
    trial.control,
    trial.law,
)
route = gate.key
b, w, z, l = gate.b, gate.w, gate.z, gen.l
RATE = 0.15
SEEDS = range(117101001, 117101004)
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
        params = trial.mid.train(system, np.random.default_rng(seed + 30000), RATE)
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


def forward(base, head, x, maps, code, arm):
    code = trial.early.canonical(code)
    if arm == "memory":
        return trial.early.route(base, head, x, maps, code)[:2]
    safe = trial.mid.last.certify(x, head, maps).all(1).numpy() & (code == 255)
    got = np.full_like(code, 255)
    general = (x[:, -1] @ head).sign()
    if not safe.all():
        idx = torch.from_numpy(np.flatnonzero(~safe))
        y, live, bak, read, _, q = trial.mid.circuit(
            base, x[idx], maps, code[~safe], False
        )
        keys.undo(live, q, bak)
        got[~safe] = read
        general[idx] = (y @ head).sign()
    return general, got


def prepare(net, k, arm, base, head):
    maps = gen.P @ k[15].T if arm in ("adapter", "raw", "dense") else None
    aux = fast.prepare(net) if arm not in ("adapter", "dense", "matched") else None
    return maps, aux, trial.mid.last.compile_maps(base, head)


def allpairs(post, task, event, aux):
    maps, r, s, scale = aux
    n = len(post)
    sel = (3 * fast.SITE + task)[:, None]
    t = np.take_along_axis((post @ maps).reshape(n, 3, 12), sel, axis=2)
    due = event.due[:, None, None]
    a = t[:, 1:] * due
    timeout = abs(t[:, :1] - a).sum(-1)
    p = post.reshape(n, 2, 3, 16)
    diff = (
        (p[:, 0, :2] * r[None, :, None] - p[:, 1, :2] * s[None, :, None]) * due * scale
    )
    v = np.empty((n, 2, 4, 4))
    v[:, :, fast.SITE, fast.SITE] = abs(diff.sum(2))[:, :, None]
    v[:, :, fast.I, fast.J] = v[:, :, fast.J, fast.I] = abs(diff @ fast.PAIR)
    total = timeout[:, :, None] + np.maximum(v, abs(a)[:, :, :, None]).sum(2)
    return 0.935 * (0.5 + total.transpose(0, 2, 1).reshape(n, 8) / 8)


def arm_step(arm, model, net, rho, kernel, wires, env, rng, maps):
    base, head, D, params = model
    maps, aux, projections = maps
    t0 = now()
    past, g = gate.history(rng, wires, env[0], RATE)
    ledger = [(past, g)]
    t1 = now()
    initial = gate.start(net, kernel, past, g, params)
    eps = params["eps"]
    state = (gen.reset(initial, 35), 0.5)
    t2 = now()
    edited = g.copy()
    edited[:40, 0] *= -1
    before = gate.start(net, kernel, past, edited, params)
    restored = gate.start(net, kernel, past, g, params)
    after = gate.start(net, kernel, past, edited, params)
    assert np.array_equal(initial, restored) and np.array_equal(before, after)
    clock = [t1 - t0, t2 - t1, 0, 0, now() - t2]
    acts = []
    preds = []
    generals = []
    stats = np.zeros(4, dtype=np.int64)
    for i in range(4):
        t0 = now()
        mode = (env[0], env[1], env[2], env[0])[i]
        dev, obs = gate.data.draw(rng, wires, mode, RATE)
        event = gen.start(rng, dev)
        x, y = l.extended(rng, obs, 8)
        t1 = now()
        first = gen.evidence(net, kernel, event, obs)
        weights = trial.forecast(state, first, params)[int(arm == "no_feedback")]
        seen_time = now()
        h = base.layer(x, 0)
        x1 = base.layer(h, 1)
        cue = (h[:, -1] @ D).sign().numpy() if arm not in ("raw", "dense") else obs
        if arm == "adapter":
            p = (1 - eps) * gen.fit.t.tree(weights @ maps, cue) + eps / 16
        elif arm in ("raw", "dense"):
            p = (1 - eps) * np.take_along_axis(
                weights @ maps, 15 ^ b.f.index(obs)[:, None] ^ np.arange(16), 1
            ) + eps / 16
        else:
            p = route.full(gen.signed(weights, rho, cue) * (1 - eps)) / 16
        post = control.posterior(net, event, p)
        if arm not in ("memory", "full"):
            general = trial.early.route(base, head, x1, projections)[0]
        if arm in ("matched", "dense", "adapter"):
            scores = gen.d0.util.contraction(post, dev.task, net, event, False)[0]
        elif arm == "fast":
            scores = allpairs(post, dev.task, event, aux)
        else:
            code, ctx = fast.plan(post, dev.task, event, aux)
            if arm in ("memory", "full"):
                general, code = forward(base, head, x1, projections, code, arm)
            scores = fast.finish(code, ctx)
            del ctx
        j = b.t.choose(event, scores)
        t2 = now()
        log = z.execute(dev, event, j)
        ledger.append((log, obs))
        truth, side, seen = b.c.query(dev, dev.task)
        t3 = now()
        value = b.decode(net, log, p).round(12)
        pred = b.c.infer(b.c.take(value, dev.task), side, seen)
        t4 = now()
        state = trial.forecast(state, gen.evidence(net, kernel, log, obs), params)[2]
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
    maps = prepare(net, k, arm, model[0], model[1])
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
                mode, model, net, rho, k, w, world.paths(True)[idx], rng, maps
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
