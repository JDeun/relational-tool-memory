"""R6171/72. Learn candidate selection and arbitrary sign values through a frozen LLM."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_fit as fit
import rtm_repair_triplet_memory as memory
import torch
from torch import nn

adapter = fit.adapter
reader = fit.reader
io = fit.io
REG = "e5b838a1d804370b058ac624370b8322254beef6"
SOURCE = "d23ea40c08cb15ddf2533664414eb3fddc0ac8ee2653a24d4e07b2e6b40816cb"
ARMS = (
    "joint",
    "episode",
    "triplet",
    "off",
    "uniform",
    "rotate",
    "logistic",
    "outside",
)
SEEDS = (617002, 617003)
N = 8192
PREFIX = ("two", "three")


def candidates(a, prefix, mode="clean"):
    def t(k):
        return torch.from_numpy(a[prefix + "_" + k])

    correct = torch.from_numpy(np.where(a[prefix + "_receipt"] == "", 1, -1))
    sign = (t("report") * correct).float()
    if mode == "damage":
        sign[:, 0] *= -1
    elif mode == "rotate":
        sign = sign.roll(1, dims=1)
    elif mode != "clean":
        raise ValueError("Unknown intervention")
    raw = t("raw").float()
    keys, bins = memory.candidates(t("source"), t("context"), sign, t("query"), raw)
    return keys, bins, raw


def train(method, seed, a, training, read, scale):
    torch.manual_seed(seed)
    m = memory.TripletMemory()
    dim = read(np.arange(3)).x.shape[-1]
    if method == "joint":
        model = nn.ParameterList([nn.Parameter(torch.randn(2, dim) * 0.1)])
    elif method == "logistic":
        model = nn.Linear(3, 1)
    elif method == "outside":
        width = (2 * dim - 1) // 5
        model = nn.Sequential(nn.Linear(3, width), nn.Tanh(), nn.Linear(width, 1))
    else:
        raise ValueError(method)
    params = list(model.parameters()) + list(m.parameters())
    opt = torch.optim.Adam(params, lr=0.03)
    keys, bins, raw = training
    start = perf_counter()
    history = []
    for j in range(0, N, 32):
        opt.zero_grad()
        sl = slice(j, j + 32)
        y = torch.from_numpy(a["train_target"][sl] == 1).double()
        val, _ = m(keys[sl], bins[sl])
        z = torch.stack((raw[sl], val), 1)
        w = read(a["train_pair"][sl])
        if method == "joint":
            u = fit.inputs(w, z, nn.functional.normalize(model[0], dim=1))
            pred = adapter.balance(w.read(u)[1])
        else:
            x = torch.cat([z, (adapter.balance(w.raw) / scale).float()[:, None]], 1)
            pred = model(x).flatten().double()
        loss = nn.functional.binary_cross_entropy_with_logits(pred, y)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite fit")
        loss.backward()
        opt.step()
        history.append(loss.item())
    elapsed = perf_counter() - start
    saved = {method + "_" + k: v.numpy() for k, v in model.state_dict().items()}
    saved.update({method + "Mem_" + k: v.numpy() for k, v in m.state_dict().items()})
    saved[method + "Loss"] = np.asarray(history)
    return m, model, saved, elapsed, sum(p.numel() for p in params)


@torch.no_grad()
def predict(learners, a, prefix, clean, read, scale):
    keys, bins, raw = clean
    m, inside = learners["joint"]
    dirs = nn.functional.normalize(inside[0], dim=1)

    def feature(args):
        k, b, r = args
        return torch.stack((r, m(k, b)[0]), 1)

    z = feature(clean)
    uniform = torch.stack((raw, m.values.tanh()[bins].mean(1)), 1)
    shifted = feature(candidates(a, prefix, "rotate"))
    bad = feature(candidates(a, prefix, "damage"))
    restored = feature(candidates(a, prefix))
    variants = torch.stack(
        [
            z,
            z * torch.tensor([1.0, 0.0]),
            z * torch.tensor([0.0, 1.0]),
            torch.zeros_like(z),
            uniform,
            shifted,
            bad,
            restored,
        ]
    )
    logits = []
    samples = []
    ratio = gap = 0.0
    pair = a[prefix + "_pair"]
    for start in range(0, len(raw), 64):
        sl = slice(start, start + 64)
        w = read(pair[sl])
        ys = []
        hs = []
        for j, signal in enumerate(variants[:, sl]):
            u = fit.inputs(w, signal, dirs)
            h, y = w.read(u)
            if j in (0, 6, 7):
                hs.append(h)
            ys.append(y)
            ratio = max(
                ratio, float((torch.linalg.vector_norm(u - w.x, dim=-1) / w.norm).max())
            )
        if not torch.equal(hs[0], hs[2]) or not torch.equal(ys[0], ys[7]):
            raise ValueError("Inexact correction")
        samples.append(torch.stack(hs)[:, 0])
        gap = max(gap, float((ys[3] - w.raw).abs().max()))
        logits.append(torch.stack(ys))
    if ratio > 0.20001 or gap > 0.001:
        raise ValueError("Tail control")
    logits = torch.cat(logits, 1)
    base = adapter.balance(read(pair).raw)
    extras = []
    for method in ("logistic", "outside"):
        em, model = learners[method]
        x = torch.stack((raw, em(keys, bins)[0], (base / scale).float()), 1)
        extras.append(model(x).flatten().double())
    scores = torch.stack([*adapter.balance(logits[:6]), *extras])
    if not torch.isfinite(scores).all() or not torch.isfinite(logits).all():
        raise ValueError("Nonfinite prediction")
    return {"ratio": ratio, "offGap": gap, "corrections": len(raw)}, {
        "signals": variants.numpy(),
        "logits": logits.numpy(),
        "score": scores.numpy(),
        "samples": torch.stack(samples, 1).numpy(),
    }


@torch.no_grad()
def audit(net, tok, a, read, dirs, saved):
    checks = []
    for prefix in PREFIX:
        pair = a[prefix + "_pair"]
        idx = np.linspace(0, len(pair) - 1, 4, dtype=int)
        w = read(pair[idx])
        for k in (0, 6):
            g = saved[prefix + "_signals"][k, idx]
            u = fit.inputs(w, torch.from_numpy(g), dirs).flatten(0, 1).numpy()
            ref = saved[prefix + "_logits"][k, idx].reshape(-1, 2)
            ids, gaps = adapter.tail.live(
                net,
                tok,
                a["prompts"][pair[idx]].ravel(),
                np.stack([u, u]),
                np.stack([ref, ref]),
                w.ids,
            )
            checks.append([len(set(ids)), max(gaps)])
    w = read(np.arange(6, 30))
    signals = torch.from_numpy(saved["two_signals"][0, ::16])
    general = fit.ordinary.measure(
        w.raw.numpy(),
        w.read(w.x)[1].numpy(),
        w.read(fit.inputs(w, signals, dirs))[1].numpy(),
    )
    if general["flipCount"][1] or general["maxLogit"][1] > 0.001:
        raise ValueError("Changed ordinary prompt")
    return checks, {"general_" + k: v for k, v in general.items()}


def run(name, model, root, out):
    torch.set_num_threads(4)
    n = {"qwen": 6171, "gemma": 6172}[name]
    dest = out / f"rtm-autoresearch-{n}-prefix-repair-triplet-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(root / "rtm-autoresearch-6170-prefix-repair-triplet-data.json", SOURCE)
    capture = reader.capture
    x = np.concatenate([a["prompts"], fit.ordinary.prompts()])
    net, tok, rev, mapped = capture.read.reader(name, model, out)
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Unfrozen model")
    versions = [p._version for p in net.parameters()]
    before = capture.read.ordinary(net, tok)
    meta, rows = capture.capture(
        net, tok, {"prompts": x.ravel(), "records": np.array(["Error:"])}, name
    )

    def read(ids):
        j = 2 * ids[:, None] + np.arange(2)
        return adapter.TwoWrites(
            net, name, {k: rows[k][j] for k in reader.FIELDS}, meta
        )

    base = adapter.balance(read(np.arange(6)).raw)
    scale = base[a["train_pair"]].square().mean().sqrt().clamp_min(1e-7)
    training = candidates(a, "train")
    held = {prefix: candidates(a, prefix) for prefix in PREFIX}
    results = []
    details = []
    for seed in SEEDS:
        learners = {}
        info = {"seed": seed}
        result = {}
        for method in ("joint", "logistic", "outside"):
            m, head, arrays, timing, size = train(
                method, seed, a, training, read, scale
            )
            learners[method] = (m, head)
            result.update(arrays)
            info[method] = {"time": timing, "size": size}
        dirs = nn.functional.normalize(learners["joint"][1][0].detach(), dim=1)
        result["directions"] = dirs.numpy()
        for prefix in PREFIX:
            info[prefix], arrays = predict(
                learners, a, prefix, held[prefix], read, scale
            )
            result.update({prefix + "_" + k: v for k, v in arrays.items()})
        info["live"], arrays = audit(net, tok, a, read, dirs, result)
        result.update(arrays)
        results.append(result)
        details.append(info)
        print("finished seed", seed, flush=True)
    if (
        versions != [p._version for p in net.parameters()]
        or any(p.grad is not None for p in net.parameters())
        or not torch.equal(before, capture.read.ordinary(net, tok))
    ):
        raise ValueError("Backbone changed")
    io.save(
        dest,
        {
            "run": n,
            "name": name,
            "source": SOURCE,
            "registration": REG,
            "revision": rev,
            "mapped": mapped,
            "arms": ARMS,
            "seeds": SEEDS,
            "details": details,
            "layout": "Two training seeds. Signals and logits are six internal arms then damaged and restored. Each 64-case chunk saves the first hidden states, with all cases compared in memory. Score includes both external fits. No held targets.",
            **meta,
        },
        {
            **{k: np.stack([v[k] for v in results]) for k in results[0]},
            "base": base.numpy(),
            "scale": scale.numpy(),
            **{"capture_" + k: rows[k] for k in reader.FIELDS},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
