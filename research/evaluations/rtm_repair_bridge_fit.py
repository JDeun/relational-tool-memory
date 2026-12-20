"""R6149–50. Fit confidence on verified development histories only."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_bridge_memory as memory
import rtm_repair_fit as fit
import torch
from torch import nn

adapter = fit.adapter
reader = fit.reader
io = fit.io
REG = "0aa5fea3834b2df1719eb20b5d0928cb578c1be5"
SOURCE = "4c1998cd3bca6f0bcbcc55b611e8958b3fdc97227c9957c6964b1280a4a93294"
N = 1536
SEED = 614802
ARMS = ("joint", "episode", "adjusted", "off", "logistic", "outside")


def features(a, sl, m, damaged=False):
    source, context, query = [
        torch.from_numpy(a[k][sl]) for k in ("source", "context", "query")
    ]
    sign = torch.from_numpy(
        a["report"][sl] * np.where(a["receipt"][sl] == "", 1, -1)
    ).float()
    if damaged:
        sign[:, 0] *= -1
    relation = m(source, context, sign, query)[:, 0]
    current = torch.from_numpy(a["raw"][sl]).float()
    return torch.stack([current, current * relation], 1)


def train(which, a, read, scale):
    torch.manual_seed(SEED)
    m = memory.SignedMemory(learned=True)
    d = read(np.arange(3)).x.shape[-1]
    if which == "joint":
        model = nn.ParameterList([nn.Parameter(torch.randn(2, d) * 0.1)])
    elif which == "logistic":
        model = nn.Linear(3, 1)
    else:
        width = (2 * d - 1) // 5
        model = nn.Sequential(nn.Linear(3, width), nn.Tanh(), nn.Linear(width, 1))
    params = list(model.parameters()) + list(m.parameters())
    opt = torch.optim.Adam(params, lr=0.04)

    def predict(sl):
        z = features(a, sl, m)
        w = read(a["pair"][sl])
        if which == "joint":
            v = fit.inputs(w, z, nn.functional.normalize(model[0], dim=1))
            return adapter.balance(w.read(v)[1])
        x = torch.cat([z, (adapter.balance(w.raw) / scale).float()[:, None]], 1)
        return model(x).flatten().double()

    start = perf_counter()
    losses = []
    for j in range(0, N, 32):
        opt.zero_grad()
        sl = slice(j, j + 32)
        y = torch.from_numpy(a["train"][sl] == 1).double()
        loss = nn.functional.binary_cross_entropy_with_logits(predict(sl), y)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p in m.parameters():
                p.clamp_(-1, 1)
        losses.append(loss.item())
    elapsed = perf_counter() - start
    with torch.no_grad():
        saved = {which + "_" + k: v.numpy() for k, v in model.state_dict().items()}
        saved[which + "Edge"] = np.array([m.positive.item(), m.negative.item()])
        saved[which + "Loss"] = np.asarray(losses)
        pred = (
            nn.functional.normalize(model[0], dim=1)
            if which == "joint"
            else predict(slice(N, None))
        )
    return m, pred, saved, elapsed, sum(p.numel() for p in params)


@torch.no_grad()
def evaluate(a, read, m, dirs):
    z, b, r = (features(a, slice(N, None), m, f) for f in (False, True, False))
    variants = torch.stack(
        [
            z,
            z * torch.tensor([1.0, 0.0]),
            z * torch.tensor([0.0, 1.0]),
            torch.zeros_like(z),
            b,
            r,
        ]
    )
    states = []
    logits = []
    ratio = gap = 0.0
    for j in range(0, len(z), 32):
        sl = slice(j, j + 32)
        w = read(a["pair"][N:][sl])
        hs = []
        ys = []
        for k, s in enumerate(variants[:, sl]):
            u = fit.inputs(w, s, dirs)
            h, y = w.read(u)
            if k in (0, 4, 5):
                hs.append(h)
            ys.append(y)
            ratio = max(
                ratio, float((torch.linalg.vector_norm(u - w.x, dim=-1) / w.norm).max())
            )
        gap = max(gap, float((ys[3] - w.raw).abs().max()))
        states.append(torch.stack(hs))
        logits.append(torch.stack(ys))
    states = torch.cat(states, 1)
    logits = torch.cat(logits, 1)
    if not torch.equal(states[0], states[2]) or not torch.equal(logits[0], logits[5]):
        raise ValueError("Correction failed")
    if not torch.isfinite(logits).all() or ratio > 0.20001 or gap > 1e-3:
        raise ValueError("Invalid replay")
    return variants, states, logits, ratio, gap


def run(name, model, root, out):
    torch.set_num_threads(4)
    n = {"qwen": 6149, "gemma": 6150}[name]
    dest = out / f"rtm-autoresearch-{n}-prefix-repair-bridge-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(root / "rtm-autoresearch-6148-prefix-repair-bridge-data.json", SOURCE)
    if (
        a["train"].shape != (N,)
        or a["prompts"].shape != (6, 2)
        or len(a["raw"]) != N + 384
    ):
        raise ValueError("Invalid split")
    x = np.concatenate((a["prompts"], fit.ordinary.prompts()))
    net, tok, rev, mapped = reader.capture.read.reader(name, model, out)
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Unfrozen model")
    versions = [p._version for p in net.parameters()]
    before = reader.capture.read.ordinary(net, tok)
    meta, rows = reader.capture.capture(
        net, tok, {"prompts": x.ravel(), "records": np.array(["Error:"])}, name
    )

    meta_fit, arrays = fit_cohort(name, a, x, net, tok, meta, rows, versions, before)
    io.save(
        dest,
        {
            "run": n,
            "name": name,
            "registration": REG,
            "source": SOURCE,
            "revision": rev,
            "mapped": mapped,
            "seed": SEED,
            "arms": ARMS,
            **meta_fit,
        },
        arrays,
    )


def fit_cohort(name, a, x, net, tok, meta, rows, versions, before):
    def read(ids):
        j = 2 * ids[:, None] + np.arange(2)
        return adapter.TwoWrites(
            net, name, {k: rows[k][j] for k in reader.FIELDS}, meta
        )

    base = adapter.balance(read(np.arange(6)).raw)
    scale = base[a["pair"][:N]].square().mean().sqrt().clamp_min(1e-7)
    saved = {}
    pred = {}
    times = {}
    size = {}
    for method in ("joint", "logistic", "outside"):
        m, pred[method], arrays, times[method], size[method] = train(
            method, a, read, scale
        )
        if method == "joint":
            joint = m
        saved.update(arrays)
    dirs = pred["joint"]
    variants, states, logits, ratio, gap = evaluate(a, read, joint, dirs)
    margin = torch.stack(
        [*adapter.balance(logits[:4]), pred["logistic"], pred["outside"]]
    )
    with torch.no_grad():
        w = read(np.arange(6, 30))
        v = fit.inputs(w, variants[0, ::16], dirs)
        general = fit.ordinary.measure(
            w.raw.numpy(), w.read(w.x)[1].numpy(), w.read(v)[1].numpy()
        )
        selected = np.array([0, 127, 255, 383])
        idx = a["pair"][N:][selected]
        w = read(idx)
        checks = []
        for j in (0, 4):
            u = fit.inputs(w, variants[j, selected], dirs).flatten(0, 1).numpy()
            ref = logits[j, selected].flatten(0, 1).numpy()
            ids, errors = adapter.tail.live(
                net, tok, x[idx].ravel(), np.stack([u, u]), np.stack([ref, ref]), w.ids
            )
            checks.append([len(set(ids)), max(errors)])
    if (
        not torch.isfinite(margin).all()
        or general["flipCount"][1]
        or general["maxLogit"][1] > 1e-3
        or versions != [p._version for p in net.parameters()]
        or any(p.grad is not None for p in net.parameters())
        or not torch.equal(before, reader.capture.read.ordinary(net, tok))
    ):
        raise ValueError("Frozen reader audit failed")
    return (
        {
            "times": times,
            "size": size,
            "live": checks,
            "ratio": ratio,
            "offGap": gap,
            "ordinary": [len(before), 0],
            "layout": "Margins in arm order. Variants and logits joint, raw write, adjusted write, off, damaged, restored. States joint, damaged, restored. Forced ordinary uses every sixteenth held case.",
            **meta,
        },
        {
            "score": margin.numpy(),
            "signals": variants.numpy(),
            "logits": logits.numpy(),
            "states": states.numpy(),
            "directions": dirs.numpy(),
            "base": base.numpy(),
            "scale": scale.numpy(),
            **saved,
            **{"general_" + k: t for k, t in general.items()},
            **{"capture_" + k: rows[k] for k in reader.FIELDS},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
