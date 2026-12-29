"""Deterministic forecasts and a separate fresh-process miniature CPU diagnostic."""

import json
import resource
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_russetprinia as engine
import torch

world, b = engine.run.split, engine.engine.b
gen = engine.g
RATE = 0.155
SEEDS = range(138301001, 138301004)
ARMS = tuple(
    name + "_" + option
    for option in ("keep", "rebuild")
    for name in (
        "memory",
        "external",
        "quarter",
        "matched",
        "legacy",
        "discrete",
        "pooled",
        "old",
        "raw",
        "adapter",
    )
)


def train(seed, folder):
    rng = np.random.default_rng(seed)
    base, head, dec = b.i.fit(seed, rng)
    env = np.random.default_rng(seed + 90000)
    net, rho = gen.train(env)
    system = (base, head, dec[0], net, rho, b.f.kernel(rho), gen.links(env))
    with torch.no_grad():
        t0 = now()
        params = engine.run.train_routes(system, dec[1], seed, RATE)
        t1 = now()
        params["amounts"] = engine.run.calibrate_amount(system, params, seed, RATE)
        t2 = now()
        params["old"] = engine.run.prior.train(
            system, dec[1], np.random.default_rng(seed + 30000), RATE
        )
        assert params["old"]["eps"] == params["eps"]
    (folder / "fit.json").write_text(json.dumps(params, allow_nan=False))
    np.savez(
        folder / "fit.npz",
        **{k: t.numpy() for k, t in base.w.items()},
        head=head.numpy(),
        decoder=dec[0].numpy(),
        second=dec[1].numpy(),
    )

    return [t1 - t0, t2 - t1]


def load(seed, folder, arm):
    _, _, base, _ = b.i.j.r.init(seed)
    with np.load(folder / "fit.npz", allow_pickle=False) as data:
        base.w = {k: torch.from_numpy(data[k]) for k in base.w}
        d = torch.from_numpy(data["decoder"]) if arm.startswith("adapter") else None
        D = None
        head = torch.from_numpy(data["head"])
    return base, head, d, json.loads((folder / "fit.json").read_text()), D


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def paths287():
    return [(23 + i, 23 + (i + 5) % 12, 23 + (i + 11) % 12) for i in range(12)]


def order(seed):
    offset = 4 * (seed % 1000 - 1)
    return [(i + offset) % 12 for i in range(8)]


def modes(index, shared):
    j = (7 * index + 11 * shared) % len(ARMS)
    return ARMS[j:] + ARMS[:j]


def exercise(system, params, D, arm, seed, shared, paths):
    before = peak()
    history = []
    times = []
    for idx in paths:
        begin = now()
        rng = np.random.default_rng(seed + 71000 + 100 * (seed % 1000 - 1) + idx)
        view = engine.View(system, arm, shared)
        past, notes, blocks = engine.draw(
            rng,
            np.random.default_rng(seed + 11000 + 100 * (seed % 1000 - 1) + idx),
            system[-1],
            paths287()[idx],
            RATE,
            idx % 2 == 0,
        )
        prep = now() - begin
        trace, logs, clock = engine.chain(view, params, past, notes, blocks)
        clock[0] += prep
        history.append((view, past, notes, blocks, trace, logs))
        times.append([now() - begin, *clock])
    initial = peak()
    refs = []
    for stage in range(3):
        for i, (view, past, notes, blocks, trace, logs) in enumerate(history):
            begin = now()
            if stage == 1:
                source = notes
            else:
                source = notes.copy()
                source[:19, 3] *= -1
            active = blocks if shared or stage == 1 else engine.alter(blocks)
            modified = engine.chain(view, params, past, source, active)[0]
            times[i].append(now() - begin)
            if stage == 0:
                refs.append(modified)
            else:
                assert engine.prior.same(modified, trace if stage == 1 else refs[i])
    end = peak()
    scores = []
    acts = []
    preds = []
    generals = []
    for view, past, notes, blocks, trace, logs in history:
        ok = np.concatenate([r[4] for r in trace])
        scores.append(
            [
                int(ok[:, :, 0].sum()),
                int(ok[:, :, 1].sum()),
                int(ok.all(-1).sum()),
                sum(int(r[5].sum()) for r in trace),
            ]
        )
        acts.append(np.concatenate([r[0] for r in trace]))
        preds.append(np.concatenate([r[2] for r in trace]))
        generals.append(
            np.concatenate(
                [np.column_stack((r[3], r[7].reshape(len(r[3]), -1))) for r in trace]
            )
        )
    ns = np.array(times)
    cold = ns[:, 0]
    total = cold + ns[:, 6:].sum(1)
    hits = sum(r[2] for r in scores)

    def metrics(t):
        return [
            int(t.sum()),
            float(np.median(t)),
            float(np.quantile(t, 0.95)),
            float(t.sum() / hits),
        ]

    info = {
        "seed": seed,
        "arm": arm,
        "shared": shared,
        "params": params,
        "ns": times,
        "before": before,
        "initial": initial,
        "peak": end,
        "cold": metrics(cold),
        "total": metrics(total),
        "scores": scores,
        "order": paths,
        "routes": [[v.routes.count(k) for k in world.PAIRS] for v, *_ in history],
        "views": np.sum([v.sizes() for v, *_ in history], axis=0).tolist(),
        "counts": np.sum([v.c for v, *_ in history], 0).tolist(),
    }
    return info, np.array(acts), np.array(preds), np.array(generals)


@torch.no_grad()
def run(seed, folder, arm, shared):
    torch.set_num_threads(1)
    base, head, d, params, D = load(seed, folder, arm)
    rng = np.random.default_rng(seed + 90000)
    net, rho = gen.train(rng)
    system = base, head, d, net, rho, b.f.kernel(rho), gen.links(rng)
    return exercise(system, params, D, arm, seed, shared, order(seed))


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    out = []
    for seed in seeds:
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            train(seed, folder)
            for shared in (False, True):
                arms = {k: run(seed, folder, k, shared) for k in ARMS}

                def compare(v, arms=arms):
                    return [
                        int((v[1] != arms["memory_keep"][1]).sum()),
                        int((v[2] != arms["memory_keep"][2]).any(-1).sum()),
                    ]

                assert all(
                    np.array_equal(a[3], arms["memory_keep"][3]) for a in arms.values()
                )
                assert all(
                    compare(arms[k]) == [0, 0]
                    for k in ("external_keep", "external_rebuild", "memory_rebuild")
                )
                assert (
                    arms["memory_keep"][0]["routes"]
                    == arms["external_keep"][0]["routes"]
                )
                for key in ARMS[:10]:
                    assert all(
                        np.array_equal(u, v)
                        for u, v in zip(
                            arms[key][1:],
                            arms[key.replace("_keep", "_rebuild")][1:],
                            strict=True,
                        )
                    )
                out.append(
                    {
                        "seed": seed,
                        "params": json.loads((folder / "fit.json").read_text()),
                        "shared": shared,
                        "scores": {k: y[0]["scores"] for k, y in arms.items()},
                        "changes": {k: compare(y) for k, y in arms.items()},
                        "counts": {k: y[0]["counts"] for k, y in arms.items()},
                        "routes": {k: y[0]["routes"] for k, y in arms.items()},
                        "views": {k: y[0]["views"] for k, y in arms.items()},
                    }
                )
    return out


def measure():
    if sys.platform != "darwin":
        raise ValueError("expected Darwin RSS in bytes")
    torch.set_num_threads(1)
    out = []
    for j, seed in enumerate(SEEDS):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            training = train(seed, folder)
            for shared in (j % 2, 1 - j % 2):
                for arm in modes(j, shared):
                    raw = subprocess.check_output(
                        [
                            sys.executable,
                            __file__,
                            "worker",
                            str(seed),
                            str(folder),
                            arm,
                            str(shared),
                        ],
                        text=True,
                    )
                    out.append(dict(json.loads(raw), fit_ns=training))
    return out


def validate(rows, ref):
    assert len(rows) == 120 and len(ref) == 6
    for j, r in enumerate(rows):
        i, pos = divmod(j, 40)
        flag = bool((pos // 20 + i) % 2)
        arm = modes(i, int(flag))[pos % 20]
        baseline = ref[2 * i + int(flag)]
        assert r["arm"] == arm and r["shared"] == baseline["shared"] == flag
        assert r["seed"] == baseline["seed"] == SEEDS[i] and r["order"] == order(
            SEEDS[i]
        )
        assert len(r["fit_ns"]) == 2 and min(r["fit_ns"]) > 0
        assert rows[40 * i]["fit_ns"] == r["fit_ns"]
        assert r["params"] == baseline["params"]
        for k in ("scores", "counts", "views", "routes"):
            assert r[k] == baseline[k][arm]
        assert r["peak"] >= r["initial"] >= r["before"] > 0
        ns = np.array(r["ns"])
        assert ns.shape == (8, 9) and np.all(ns > 0)
        assert (ns[:, 0] >= ns[:, 1:6].sum(1)).all()
        hits = sum(s[2] for s in r["scores"])
        for k, t in (("cold", ns[:, 0]), ("total", ns[:, 0] + ns[:, 6:].sum(1))):
            assert r[k] == [
                int(t.sum()),
                np.median(t),
                np.quantile(t, 0.95),
                t.sum() / hits,
            ]
    return "verified"


if __name__ == "__main__":
    if len(sys.argv) == 1:
        out = study()
    elif sys.argv[1] == "worker":
        out = run(
            int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], bool(int(sys.argv[5]))
        )[0]
    elif sys.argv[1] == "verify":
        out = validate(*[json.loads(Path(p).read_text()) for p in sys.argv[2:]])
    elif sys.argv[1] == "measure":
        out = measure()
    else:
        raise ValueError("unknown mode")
    print(json.dumps(out, sort_keys=True, allow_nan=False))
