"""One no-refit bound diagnostic on the saved layer-12 endpoints; no targets."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

REG = "3dc83f705d028368a6e34eba98a45e2ca6387245"
SEAL = "8c9ea4f41460e18e9d48df6a47a0ab48cfbbffcf54a2d3d400dfab258b403a20"
EPS = 1e-6


def bounds(z, z0, c, a):
    if (
        any(
            t.dtype != torch.float64 or not torch.isfinite(t).all()
            for t in (z, z0, c, a)
        )
        or z.ndim != 2
        or z.shape[1:] != c.shape
        or z0.shape != c.shape
        or a.shape != z.shape[:1]
    ):
        raise ValueError("Expected aligned finite FP64 tensors")
    dz = z - z0
    v = z0.relu()
    lower = a + v.square() @ c + dz @ (2 * v * c)
    sq = dz.square()
    low = lower + sq @ c.clamp_max(0)
    high = lower + sq @ c.clamp_min(0)
    exact = a + z.relu().square() @ c
    if not torch.isfinite(torch.stack([low, high, exact])).all():
        raise ArithmeticError("Numerical overflow")
    return {"low": low, "high": high, "exact": exact, "linear": lower}


def decisions(row):
    low, high, score = row["low"], row["high"], row["exact"]
    return torch.stack(
        (
            low > EPS,
            high < (-EPS),
            score > 0,
            low <= score + 1e-10,
            high >= score - 1e-10,
        ),
        dim=-1,
    )


def evaluate(net, h, passive, w):
    path = "model.layers.13."
    up = path + "mixer.up_proj"
    down = path + "mixer.down_proj"
    gamma = net.w[path + "norm.weight"].double()

    def norm(u):
        return net.norm(u.double()) * gamma

    x = norm(h)
    means = [torch.zeros_like(x[0]), norm(passive).mean(0)]
    u = net.w[up + ".weight"].double()
    d = net.w[down + ".weight"].double()
    b = net.w.get(up + ".bias")
    l = net.w.get(down + ".bias")
    c = d.T @ w
    a = h.double() @ w + (0 if l is None else l.double() @ w)
    out = {}
    for tag, x0 in zip(("zero", "mean"), means, strict=True):
        row = bounds(
            F.linear(x, u, None if b is None else b.double()),
            F.linear(x0, u, None if b is None else b.double()),
            c,
            a,
        )
        out.update({tag + "_" + k: v.numpy() for k, v in row.items()})
        out[tag + "_decisions"] = decisions(row).numpy()
    return out


@torch.no_grad()
def run(root):
    import rtm_repair_memodaydory_switch_pass as base

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any((root / "out").iterdir()):
        raise ValueError("Requires exclusive CPU and empty output")
    torch.set_num_threads(6)
    current = root.parent / "switch-b8340efd1"
    if base.io.sha(current / "heads.npz") != base.HEADS:
        raise ValueError("Wrong head seal")
    with np.load(current / "heads.npz", allow_pickle=False) as f:
        weights = torch.from_numpy(f["read"])
    data = base.io.load(current / "out" / "trace.json", SEAL)
    x = torch.from_numpy(data["positive_h12"])
    del data
    passive = base.io.load(
        root.parent / "ladder-f86cbe711" / "out" / "recap.json", base.TRAIN
    )["states"]
    prior = torch.from_numpy(passive[:, :, 3].copy().reshape(8, 24, 3072))
    net = base.load_native(root.parent / "checkpoint")
    rows = []
    for t in range(8):
        rows.append(
            evaluate(net, x[t], prior[torch.arange(8) != t].flatten(0, 1), weights[t])
        )
        print("completed fold", t, flush=True)
    trace = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    p = root / "out" / "trace.json"
    base.io.save(p, {"registration": REG, "input": SEAL, "epsilon": EPS}, trace)
    bits = {tag: trace[tag + "_decisions"].tolist() for tag in ("zero", "mean")}
    bits.update(registration=REG, trace=base.io.sha(p))
    with (root / "out" / "decisions.json").open("x") as f:
        json.dump(bits, f, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
