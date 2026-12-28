"""Deterministic forecasts and a separate fresh-process miniature CPU diagnostic."""

import json
import resource
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_quartzprion as gate
import rtm_repair_memodaydory_rustmartin as a
import torch

f, gen, o, r = gate.fast, gate.t, gate.o, gate.r
b, w, z, l = f.b, f.w, gen.z, f.l
SEEDS = range(99701001, 99701004)
ARMS = (
    "full",
    "adapter",
    "gate",
    "short",
    "raw",
    "gate_direct",
    "direct",
    "table",
    "sign",
)


def train(seed, folder):
    rng = np.random.default_rng(seed)
    base, head, dec = b.i.fit(seed, rng)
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
    return base, head, d


def forward(base, x, cue, rel, arm):
    if arm == "full":
        return gen.late.forward(base, x, cue, rel, "late")
    score = []

    def core(*args):
        reads, amp, _ = f.terminal(
            l.prepare(*args), rel, arm in ("direct", "gate_direct")
        )
        score.append(amp * cue)
        return reads

    return w.Dory(base.c, base.w, core).layer(x, 2), score[0]


def arm_step(arm, model, net, rho, kernel, wires, env, rng):
    base, head, D = model
    t0 = now()
    old, g = gen.history(rng, wires, env[0])
    ledger = [(old, g)]
    t1 = now()
    initial = b.s.trust(net, kernel, old, g)
    state = initial
    anchor = gen.g.reset(initial)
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
        first = b.e.likelihood(net, kernel, event, obs)
        weights = r.priors("group", state, initial, first, anchor)
        seen_time = now()
        h = base.layer(x, 0)
        x1 = base.layer(h, 1)
        if arm in ("full", "short", "gate", "direct", "gate_direct"):
            cue = (h[:, -1] @ D).sign()
            rel = b.vec(rho * (weights @ b.f.R))
            output, val = forward(base, x1, cue, rel, arm)
            tab = gen.tables(kernel, weights, cue.numpy().astype(int))
            before = (rel * cue).numpy()
            after = val.numpy()
            if arm in ("gate", "gate_direct"):
                after = np.where(gate.changed(weights), after, before)
            p = o.tilt(tab, before, after)
        else:
            output = base.layer(x1, 2)
            if arm == "sign":
                p = b.probs((h[:, -1] @ D).sign().numpy() * (rho * (weights @ b.f.R)))
            elif arm == "adapter":
                p = gen.tree(weights @ kernel[15].T, (h[:, -1] @ D).sign().numpy())
            elif arm == "table":
                p = gen.tables(
                    kernel, weights, (h[:, -1] @ D).sign().numpy().astype(int)
                )
            else:
                assert arm == "raw"
                p = gen.tables(kernel, weights, obs)
        general = (output[:, -1] @ head).sign()
        post = b.d.norm(b.e.posterior(net, event)[1] * p[:, b.d.U])
        j = b.t.choose(event, a.contraction(post, dev.task, net, event, False)[0])
        t2 = now()
        log = z.execute(dev, event, j)
        ledger.append((log, obs))
        truth, side, seen = b.c.query(dev, dev.task)
        t3 = now()
        value = b.decode(net, log, p)
        pred = b.c.infer(b.c.take(value, dev.task), side, seen)
        t4 = now()
        state = r.settle("group", state, b.e.likelihood(net, kernel, log, obs), anchor)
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


@torch.no_grad()
def run(seed, folder, arm):
    torch.set_num_threads(1)
    model = load(seed, folder, arm)
    rng = np.random.default_rng(seed + 40000)
    net, rho = gen.train(rng)
    k, w = b.f.kernel(rho), gen.links(rng)
    before = peak()
    times = []
    scores = []
    acts = []
    preds = []
    generals = []
    for env in gen.PATHS:
        s, j, p, t, general = arm_step(arm, model, net, rho, k, w, env, rng)
        scores.append(s)
        generals.append(general)
        times.append(t)
        acts.append(j)
        preds.append(p)
    after = peak()
    a = np.asarray(times)
    total = int(a[:, 0].sum())
    res = {
        "seed": seed,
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
                    int((v[1] != arms["short"][1]).sum()),
                    int((v[2] != arms["short"][2]).any(-1).sum()),
                ]

            assert compare(arms["direct"]) == compare(arms["full"]) == [0, 0]
            assert all(np.array_equal(a[3], arms["full"][3]) for a in arms.values())
            assert np.array_equal(
                arms["gate"][1], arms["gate_direct"][1]
            ) and np.array_equal(arms["gate"][2], arms["gate_direct"][2])
            assert all(
                [s[3] for s in value[0]["scores"]]
                == [s[3] for s in arms["raw"][0]["scores"]]
                for value in arms.values()
            )
            out.append(
                {
                    "seed": seed,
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
        trial = ref[j // 9]
        arm = ARMS[(3 * (j // 9) + j % 9) % len(ARMS)]
        assert r["arm"] == arm and r["seed"] == trial["seed"]
        assert r["scores"] == trial["scores"][arm]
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
