"""R6224–25. Evaluate sign-antisymmetric writes with frozen triplet learners."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_write_run as replay
import torch
from torch import nn

base = replay.base
io = base.io
SOURCE = "5d78a5370e95900086fa7d59dceb60262bdf70a7117749f6a4ed5430e896988c"
REG = "2d2994c2f8235b30d8fddca1aa04db3c974cd70a"
MODES = (
    "opposite",
    "off",
    "same",
    "rawReverse",
    "rawNormal",
    "episodeReverse",
    "episodeNormal",
    "relationReverse",
    "relationNormal",
)


class FreshWrite(nn.Module):
    """Select the direction before writing. Mode 1 is a literal no-write."""

    def __init__(self, directions):
        super().__init__()
        if (
            directions.ndim != 2
            or directions.shape[0] != 2
            or not torch.allclose(
                directions.norm(dim=1), directions.new_ones(2), atol=1e-5, rtol=0
            )
        ):
            raise ValueError("Expected two unit vectors")
        self.register_buffer("directions", directions.detach().clone())

    @staticmethod
    def signal(ends, mode):
        if mode.dtype != torch.long or not ((mode >= 0) & (mode < 9)).all():
            raise ValueError("Unknown read mode")
        if ends.shape[-2:] != (2, 2) or not (ends.abs() <= 1.00001).all():
            raise ValueError("Expected bounded write signals")
        pos, neg = ends.unbind(-2)
        delta = (pos - neg) * 0.5
        m = mode[..., None]
        sign = torch.where((m == 1), 0, torch.where(m % 2 == 1, -1, 1))
        sign = torch.where(m == 0, -1, sign)
        primary = sign * delta
        raw = torch.where(m == 3, neg, pos)
        masked = torch.where(m <= 6, delta.new_tensor([1, 0]), delta.new_tensor([0, 1]))
        return torch.where(m <= 2, primary, torch.where(m <= 4, raw, primary * masked))

    def forward(self, x, ends, mode, order):
        shift = self.signal(ends, mode) @ self.directions
        return (
            x
            + 0.1
            * torch.linalg.vector_norm(x, dim=-1, keepdim=True)
            * order[:, None]
            * shift[..., None, :]
        )


def memory(fit, j, key):
    m = base.memory.TripletMemory()
    m.load_state_dict(
        {k: torch.from_numpy(fit[key + "Mem_" + k][j]) for k in ("weight", "values")}
    )
    return m.eval()


def external(fit, j, features, scaled):
    keys, bins, raw = features
    width = len(fit["outside_0.bias"][j])
    views = []
    for key, net in (
        ("logistic", nn.Linear(3, 1)),
        ("outside", nn.Sequential(nn.Linear(3, width), nn.Tanh(), nn.Linear(width, 1))),
    ):
        net.load_state_dict(
            {k: torch.from_numpy(fit[key + "_" + k][j]) for k in net.state_dict()}
        )
        val, _ = memory(fit, j, key)(keys, bins)
        x = torch.stack((raw, val, scaled.float()), 1)
        views.append(net.eval()(x).flatten().double())
    return torch.stack(views).numpy()


def endpoints(fit, j, features):
    keys, bins, raw = features
    m = memory(fit, j, "joint")
    pos, att = m(keys, bins)
    neg = (att * m.values.tanh()[bins ^ 8]).sum(1)
    return torch.stack([torch.stack([raw, pos], 1), torch.stack([-raw, neg], 1)], 1)


@torch.no_grad()
def evaluate(net, tok, fit, j, a, pre, read):
    t = perf_counter()
    x = base.candidates(a, pre)
    pair = a[pre + "_pair"]
    module = FreshWrite(torch.from_numpy(fit["directions"][j]))
    ends = endpoints(fit, j, x)
    logits = []
    hidden = []
    raw = []
    gap = ratio = 0.0
    for i in range(0, len(pair), 16):
        sl = slice(i, i + 16)
        w = read(pair[sl])
        u = module(w.x, ends[sl], torch.arange(9)[:, None], w.order)
        h, y = w.read(u)
        if not torch.isfinite(y).all() or not torch.equal(u[1], w.x):
            raise ValueError("Invalid write control")
        if i % 256 == 0:
            restored = module(w.x, ends[sl], torch.arange(9)[:, None], w.order)
            rh, ry = w.read(restored)
            if not torch.equal(h, rh) or not torch.equal(y, ry):
                raise ValueError("Inexact replay")
            hidden.append(h[:3, 0])
        gap = max(gap, float((y[1] - w.raw).abs().max()))
        ratio = max(
            ratio, float((torch.linalg.vector_norm(u - w.x, dim=-1) / w.norm).max())
        )
        logits.append(y)
        raw.append(base.adapter.balance(w.raw))
    if gap > 0.001 or ratio > 0.20001:
        raise ValueError("Frozen baseline or write norm")
    y = torch.cat(logits, 1).numpy()
    ext = external(fit, j, x, torch.cat(raw) / float(fit["scale"]))
    live = replay.live(net, tok, read, module, ends, pair, a["prompts"], y, (0, 1, 2))
    arrays = {
        "logits": y,
        "endpoints": ends.numpy(),
        "external": ext,
        "hidden": torch.stack(hidden).numpy(),
    }
    return (
        arrays,
        {"offGap": gap, "ratio": ratio, "live": live, "seconds": perf_counter() - t},
        module,
        ends,
    )


def run(name, model, root, out):
    torch.set_num_threads(4)
    num, sha = replay.MODELS[name]
    dest = out / f"rtm-autoresearch-{num + 53}-prefix-repair-fresh-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(root / "rtm-autoresearch-6223-prefix-repair-fresh-data.json", SOURCE)
    src = root / f"rtm-autoresearch-{num}-prefix-repair-triplet-{name}.json"
    fit = io.load(src, sha)
    prev = json.loads(src.read_text())
    cap = base.reader.capture
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if (
        rev != prev["revision"]
        or net.training
        or any(p.requires_grad for p in net.parameters())
    ):
        raise ValueError("Unexpected model")
    before = [p._version for p in net.parameters()]
    prompts = np.concatenate([a["prompts"], base.fit.ordinary.prompts()])
    meta, rows = cap.capture(
        net, tok, {"prompts": prompts.ravel(), "records": np.array(["Error:"])}, name
    )

    def read(ids):
        idx = 2 * ids[:, None] + np.arange(2)
        return base.adapter.TwoWrites(
            net, name, {k: rows[k][idx] for k in base.reader.FIELDS}, meta
        )

    output = []
    details = []
    for j, seed in enumerate(base.SEEDS):
        stats = {"seed": seed}
        saved = {}
        for pre in base.PREFIX:
            arrays, stats[pre], m, ends = evaluate(net, tok, fit, j, a, pre, read)
            saved.update({pre + "_" + k: v for k, v in arrays.items()})
            if pre == "two":
                saved.update(replay.ordinary(read, m, ends, (0, 1, 2)))
            print("read", seed, pre, flush=True)
        output.append(saved)
        details.append(stats)
    if before != [p._version for p in net.parameters()] or any(
        p.grad is not None for p in net.parameters()
    ):
        raise ValueError("Frozen weights changed")
    io.save(
        dest,
        {
            "run": num + 53,
            "registration": REG,
            "sources": [SOURCE, sha],
            "name": name,
            "revision": rev,
            "details": details,
            "mapped": mapped,
            "modes": MODES,
            **meta,
            "layout": "Logits by seed, write mode, row, order, A/B. Endpoint coordinates: current or inverted report, two channels. Hidden states at stride 256 for main and off. External scores: logistic then outside. Ordinary at states reverse, off, normal.",
        },
        {
            **{k: np.stack([v[k] for v in output]) for k in output[0]},
            **{"capture_" + k: rows[k] for k in base.reader.FIELDS},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
