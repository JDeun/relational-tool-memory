"""R6125/26. Same two directions, eight independent relation coefficients."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_fit as fit
import torch

io = fit.io
reader = fit.reader
REG = "f7298b73ca40712de9597b0577657b1dfb1c6ce3"
SOURCE = "ea9017e2001a0500f091c2245c40c3634172b1a83aef85031ccf1da2b0670955"


def inputs(w, z, directions):
    if z.shape[1] != 10 or directions.shape[1] % 8:
        raise ValueError("Expected eight interleaved projections")
    coeff = z[:, 2:].repeat(1, directions.shape[1] // 8)
    shift = z[:, 0, None] * directions[0] + coeff * directions[1]
    return (
        w.x[: len(z)]
        + 0.1 * w.norm[: len(z), :, None] * w.order[:, None] * shift[:, None]
    )


def variants(z):
    single = z.clone()
    single[:, 2:] = 0
    relations = z.clone()
    relations[:, 0] = 0
    scalar = z.clone()
    scalar[:, 2:] = z[:, 1, None]
    rotate = z.clone()
    rotate[:, 2:] = torch.roll(z[:, 2:], shifts=1, dims=1)
    return (z, single, relations, scalar, rotate, torch.zeros_like(z), -z, z.clone())


def collect(root, paths):
    cases = []
    for filename, digest in paths:
        path = root / filename
        raw = io.load(path, digest)
        meta = json.loads(path.read_text())
        ids = raw["reverse"][:-48].reshape(-1, 6, 2)[:, 2:].reshape(-1, 2)
        if not cases:
            ordinary = {
                k: raw[k][raw["reverse"][-48:].reshape(24, 2)] for k in reader.FIELDS
            }
            info = meta
        if (
            meta["revision"] != info["revision"]
            or meta["question"]["tokenIds"] != info["question"]["tokenIds"]
        ):
            raise ValueError("Inconsistent capture")
        cases.append({k: raw[k][ids] for k in reader.FIELDS})
    return (
        {k: np.concatenate([a[k] for a in cases]) for k in reader.FIELDS},
        ordinary,
        info,
    )


@torch.no_grad()
def inspect(w, z, directions):
    states = []
    scores = []
    latencies = []
    ratio = 0.0
    for j, feature in enumerate(variants(z)):
        start = perf_counter()
        u = inputs(w, feature, directions)
        h, y = w.read(u)
        latencies.append(perf_counter() - start)
        ratio = max(
            ratio, float((torch.linalg.vector_norm(u - w.x, dim=-1) / w.norm).max())
        )
        if j in (0, 6, 7):
            states.append(h)
        scores.append(y)
    if not torch.equal(states[0], states[2]) or not torch.equal(scores[0], scores[7]):
        raise ValueError("Routed state restoration failed")
    gap = float((scores[5] - w.raw).abs().max())
    if ratio > 0.20001 or gap > 1e-3:
        raise ValueError("Off mismatch or shift budget exceeded")
    return torch.stack(scores), torch.stack(states).numpy(), ratio, gap, latencies


def run(name, model, root, out):
    i = {"qwen": 0, "gemma": 1}[name]
    torch.set_num_threads(4)
    dest = out / f"rtm-autoresearch-{6125 + i}-prefix-repair-group-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    path = root / "rtm-autoresearch-6124-prefix-repair-group-data.json"
    a = io.load(path, SOURCE)
    src = json.loads(path.read_text())
    if (
        src["registration"] != REG
        or a["train"].shape != (32,)
        or a[name].shape != (192, 10)
    ):
        raise ValueError("Invalid input")
    cases, ordinary, meta = collect(root, src["sources"][i])
    net, tok, rev, mapped = reader.capture.read.reader(name, model, out)
    if (
        rev != meta["revision"]
        or net.training
        or any(p.requires_grad for p in net.parameters())
    ):
        raise ValueError("Unfrozen backbone")
    version = [p._version for p in net.parameters()]
    before = reader.capture.read.ordinary(net, tok)
    w = fit.adapter.TwoWrites(net, name, cases, meta)
    z = torch.from_numpy(a[name])
    y = torch.from_numpy(a["train"]).float()
    directions, curve, elapsed = fit.train(w, z, y, inputs)
    direct, arrays, times = fit.external(w, z, y)
    logits, states, ratio, gap, latencies = inspect(w, z, directions)
    margin = torch.stack([*fit.adapter.balance(logits[:5]), *direct])
    general = fit.adapter.TwoWrites(net, name, ordinary, meta)
    forced = inputs(general, z[48::6], directions)
    metrics = fit.ordinary.measure(
        general.raw.numpy(),
        general.read(general.x)[1].numpy(),
        general.read(forced)[1].numpy(),
    )
    if (
        metrics["flipCount"][1]
        or metrics["maxLogit"][1] > 1e-3
        or not torch.isfinite(margin).all()
    ):
        raise ValueError("Off failed or nonfinite")
    chosen = [48, 96, 144, 191]
    checks = []
    for j, s in ((0, z), (6, -z)):
        u = inputs(w, s, directions)[chosen].flatten(0, 1).numpy()
        ref = logits[j, chosen].flatten(0, 1).numpy()
        ids, errs = fit.adapter.tail.live(
            net,
            tok,
            a["queries"][chosen].ravel(),
            np.stack([u, u]),
            np.stack([ref, ref]),
            w.ids,
        )
        checks.append([len(set(ids)), max(errs)])
    if min(v[0] for v in checks) < 1 or max(v[1] for v in checks) > 1e-3:
        raise ValueError("Full-model check failed")
    if (
        version != [p._version for p in net.parameters()]
        or not torch.equal(before, reader.capture.read.ordinary(net, tok))
        or any(p.grad is not None for p in net.parameters())
    ):
        raise ValueError("Backbone changed")
    io.save(
        dest,
        {
            "run": 6125 + i,
            "source": SOURCE,
            "registration": REG,
            "name": name,
            "revision": rev,
            "live": checks,
            "ratio": ratio,
            "offGap": gap,
            "ordinary": [len(before), 0],
            "mapped": mapped,
            "times": {"internal": elapsed, **times},
            "tailTime": latencies,
            "internal": directions.numel(),
            "external": sum(
                v.size for k, v in arrays.items() if k.startswith("outside_")
            ),
            "layout": "First five grouped variants, logistic and MLP margins. Logits add off, reversed and restored. States retained for clean, reversed, restored. Forced general uses every sixth held row.",
        },
        {
            "directions": directions.numpy(),
            "curve": curve,
            "logits": logits.numpy(),
            "states": states,
            "score": margin.numpy(),
            **arrays,
            **{"general_" + k: v for k, v in metrics.items()},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
