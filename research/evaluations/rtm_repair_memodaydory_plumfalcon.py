"""Deterministic forecasts and a separate fresh-process miniature CPU diagnostic."""

import json
import resource
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_cloudoriole as m
import rtm_repair_memodaydory_rustmartin as a
import rtm_repair_memodaydory_sprucegull as earlier
import torch

b, w, z, l, gen = m.b, m.w, m.z, m.l, m.a
SEEDS = range(98101001, 98101004)
ARMS = ("internal", "late", "adapter", "raw", "sign", "external", "late_external")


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


def tree(tab, cue):
    m = b.m
    mom = tab @ m.FEATURES
    single, pair = m.parts(mom)
    info = tab @ np.log(pair / (single[:, m.I] * single[:, m.J]))
    idx = int(info[m.TREES].sum(1).round(13).argmax())
    edges = m.TREES[idx]
    state = np.column_stack(
        (cue * mom[:4], cue[:, m.I[edges]] * cue[:, m.J[edges]] * mom[4:][edges])
    )
    return b.prev.restore(state, idx)


def relay(inputs, r, lam, mode="internal", trace=False):
    q, k, v, g, beta = inputs
    assert mode in ("internal", "external")
    internal = mode == "internal"
    s = q.new_zeros((len(q), 4, 3, 2))
    a = u = d = None
    reads = []
    logs = []
    for t in range(q.shape[1]):
        decay = g[:, t, :, None]
        s = s * decay[..., None]
        if t > 6:
            u = u * decay
            d = d * decay
        for j in range(3):
            key = k[:, t, j]
            strength = beta[:, t, j, :, None]
            e = v[:, t, j] - w.project(s, key)
            step = strength * e
            if t == 6 and j == 2:
                a = w.EPS * strength * (1 - strength) * e
                u = key * r[..., None]
                d = key
                if internal:
                    step = step + a * r[..., None]
            elif t > 6:
                c = l.dot(key, u)
                residual = e if internal else e - c * a
                extra = l.adjust(residual, a, c, strength, lam)
                if trace:
                    logs.append(residual)
                u = u + key * (extra - strength * c)
                d = d - key * (strength * l.dot(key, d))
                if internal and lam:
                    step = step + extra * a
            s = s + w.outer(key, step)
        query = q[:, t]
        if t >= 6:
            value = m.amplitude(u, d)
            d = m.normal(query)
            if internal:
                s = s + w.outer(d * value - u, a)
            u = d * value
        reads.append(w.read(s, query))
    return torch.stack(reads, 1), s, u, a, d, logs


def forward(base, x, cue, r, arm):
    if arm in ("internal", "external"):
        return earlier.forward(base, x, cue, r, arm)
    score = []

    def core(*args):
        reads, _, u, _, d, _ = relay(
            l.prepare(*args), r, 0.25, "internal" if arm == "late" else "external"
        )
        score.append(m.amplitude(u, d).squeeze(-1) * cue)
        return reads

    hidden = w.Dory(base.c, base.w, core).layer(x, 2)
    return hidden, score[0]


def arm_step(arm, model, net, rho, kernel, wires, env, rng):
    base, head, D = model
    t0 = now()
    old, g = gen.history(rng, wires, env[0])
    ledger = [(old, g)]
    t1 = now()
    weights = b.s.trust(net, kernel, old, g)
    t2 = now()
    clock = [t1 - t0, t2 - t1, 0, 0]
    acts = []
    preds = []
    stats = np.zeros(4, dtype=np.int64)
    for _ in range(4):
        t0 = now()
        dev, obs = gen.draw(rng, 24, wires, env[1])
        r = gen.start(rng, dev)
        x, y = l.extended(rng, obs, 8)
        t1 = now()
        h = base.layer(x, 0)
        x1 = base.layer(h, 1)
        if arm in ("internal", "external", "late", "late_external"):
            rel = b.vec(rho * (weights @ b.f.R))
            output, val = forward(base, x1, (h[:, -1] @ D).sign(), rel, arm)
            p = b.probs(val.numpy())
        else:
            output = base.layer(x1, 2)
            if arm == "sign":
                p = b.probs((h[:, -1] @ D).sign().numpy() * (rho * (weights @ b.f.R)))
            elif arm == "adapter":
                p = tree(b.s.table(kernel, weights), (h[:, -1] @ D).sign().numpy())
            else:
                assert arm == "raw"
                p = b.s.table(kernel, weights)[
                    15 ^ b.f.index(obs)[:, None] ^ np.arange(16)
                ]
        general = (output[:, -1] @ head).sign()
        post = b.d.norm(b.e.posterior(net, r)[1] * p[:, b.d.U])
        j = b.t.choose(r, a.contraction(post, dev.task, net, r, False)[0])
        t2 = now()
        log = z.execute(dev, r, j)
        ledger.append((log, obs))
        truth, side, seen = b.c.query(dev, dev.task)
        t3 = now()
        value = b.decode(net, log, p)
        pred = b.c.infer(b.c.take(value, dev.task), side, seen)
        t4 = now()
        for row in b.e.likelihood(net, kernel, log, obs):
            weights = b.h.unit((weights * 31 / 32 + b.s.a.PRIOR / 32) * row)
        t5 = now()
        clock[0] += t1 - t0 + t3 - t2
        clock[1] += t5 - t4
        clock[2] += t2 - t1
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
    assert len(ledger) == 5
    return (
        stats.tolist(),
        np.concatenate(acts),
        np.concatenate(preds),
        [sum(clock), *clock],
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
    for env in gen.PATHS:
        s, j, p, t = arm_step(arm, model, net, rho, k, w, env, rng)
        scores.append(s)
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
    return res, np.array(acts), np.array(preds)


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
                    int((v[1] != arms["internal"][1]).sum()),
                    int((v[2] != arms["internal"][2]).any(-1).sum()),
                ]

            assert compare(arms["external"]) == [0, 0]
            assert np.array_equal(
                arms["late"][1], arms["late_external"][1]
            ) and np.array_equal(arms["late"][2], arms["late_external"][2])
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
            for arm in ARMS[j:] + ARMS[:j]:
                data = subprocess.check_output(
                    [sys.executable, __file__, "worker", str(seed), str(folder), arm],
                    text=True,
                )
                out.append(json.loads(data))
    return out


def validate(rows, ref):
    assert len(rows) == 21 and len(ref) == 3
    for j, r in enumerate(rows):
        trial = ref[j // 7]
        arm = ARMS[(j // 7 + j % 7) % len(ARMS)]
        assert r["arm"] == arm and r["seed"] == trial["seed"]
        assert r["scores"] == trial["scores"][arm]
        assert r["peak"] - r["initial"] == r["extra"] >= 0
        assert len(r["ns"]) == 12 and all(
            row[0] == sum(row[1:]) and min(row) > 0 for row in r["ns"]
        )
        assert sum(row[0] for row in r["ns"]) == r["total"]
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
