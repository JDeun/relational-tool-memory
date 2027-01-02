"""Deterministic forecasts and a separate fresh-process miniature CPU diagnostic."""

import json
import resource
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_rustmartin as a
import torch

b, w, z = a.b, a.w, a.z
SEEDS = range(95501001, 95501004)
ARMS = ("recurrent", "adapter", "raw", "sign", "sparse")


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


def internal(base, x, cue, r):
    evidence = []

    def core(q, k, v, log_g, beta):
        q = w.unit(q).repeat_interleave(2, dim=-2)
        k = w.unit(k).repeat_interleave(2, dim=-2)
        state = q.new_zeros((len(x), 4, 3, 2))
        ref = direction = None
        values = []
        for t in range(4):
            decay = log_g[:, t].exp()
            state = state * decay[..., None, None]
            if t == 3:
                ref = ref * decay[..., None, None]
                direction = direction * decay[..., None]
            for j in range(3):
                key = k[:, t, j]
                scale = beta[:, t, j, :, None]
                error = v[:, t, j] - w.project(state, key)
                if t == j == 2:
                    ref = state + w.outer(key, scale * error)
                    step = w.EPS * scale * (1 - scale)
                    scale = scale + step * r[..., None]
                    direction = key
                    amp = step * error
                elif t == 3:
                    ref = ref + w.outer(key, scale * (v[:, t, j] - w.project(ref, key)))
                    direction = direction - key * scale * (direction * key).sum(
                        -1, keepdim=True
                    )
                state = state + w.outer(key, scale * error)
            values.append(w.read(state, q[:, t]))
        response = w.read(w.outer(direction, amp), q[:, 3])
        evidence.append(z.evidence(state, ref, cue[..., None] * q[:, 3], response))
        return torch.stack(values, 1)

    y = w.Dory(base.c, base.w, core).layer(x, 2)
    return y, evidence[0]


def arm_step(arm, model, net, rho, kernel, wires, env, rng):
    base, head, D = model
    t0 = now()
    old, g, s = z.past(rng, wires, *env)
    ledger = z.execute(old, s, s.j)
    dev, obs, r = z.future(rng, wires, env[1], z.N)
    x, y = b.i.inputs(rng, obs)
    t1 = now()
    weights = b.s.trust(net, kernel, ledger, g)
    t2 = now()
    h = base.layer(x, 0)
    x1 = base.layer(h, 1)
    if arm in ("recurrent", "sparse"):
        rel = b.vec(rho * (weights @ b.f.R))
        output, val = internal(base, x1, (h[:, -1] @ D).sign(), rel)
        p = b.probs(val.numpy())
    else:
        output = base.layer(x1, 2)
        if arm == "sign":
            p = b.probs((h[:, -1] @ D).sign().numpy() * (rho * (weights @ b.f.R)))
        elif arm == "adapter":
            p = tree(b.s.table(kernel, weights), (h[:, -1] @ D).sign().numpy())
        else:
            assert arm == "raw"
            p = b.s.table(kernel, weights)[15 ^ b.f.index(obs)[:, None] ^ np.arange(16)]
    general = (output[:, -1] @ head).sign()
    post = b.d.norm(b.e.posterior(net, r)[1] * p[:, b.d.U])
    j = b.t.choose(r, a.contraction(post, dev.task, net, r, arm == "sparse")[0])
    t3 = now()
    log = z.execute(dev, r, j)
    t4 = now()
    value = b.decode(net, log, p)
    truth, side, seen = b.c.query(dev, dev.task)
    pred = b.c.infer(b.c.take(value, dev.task), side, seen)
    t5 = now()
    ok = truth == pred
    stats = [
        int(ok[:, :, 0].sum()),
        int(ok[:, :, 1].sum()),
        int(ok.all(-1).sum()),
        int((general == y).sum()),
    ]
    return stats, j, pred, [t5 - t0, t1 - t0 + t4 - t3, t2 - t1, t3 - t2, t5 - t4]


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


@torch.no_grad()
def run(seed, folder, arm):
    torch.set_num_threads(1)
    model = load(seed, folder, arm)
    rng = np.random.default_rng(seed + 40000)
    net, rho = z.train(rng)
    k, w = b.f.kernel(rho), z.links(rng)
    before = peak()
    times = []
    scores = []
    acts = []
    preds = []
    for env in z.PATHS:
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
                    int((v[1] != arms["recurrent"][1]).sum()),
                    int((v[2] != arms["recurrent"][2]).any(-1).sum()),
                ]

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
    assert len(rows) == 15 and len(ref) == 3
    for j, r in enumerate(rows):
        trial = ref[j // 5]
        arm = ARMS[(j // 5 + j % 5) % len(ARMS)]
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
