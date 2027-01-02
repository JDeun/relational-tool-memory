"""Training-only worker. Load the three native layers used by the sparse arms."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import rtm_repair_memodaydory_switch_route as route
import torch
from rtm_repair_memodaydory_switch_rows import fit

REGISTER = "b8340efd1dca42582960bf148bb1faf05696ff37"
HEADS = "85d4373d34c2816f5bafc198613e84e59ceee05ebeb87572b558f11050417e51"
TRAIN = "be65402e9f7270957c042e025b0017750e2b3f6d24bca5402bfac121f8098e6a"
K = 256


def expected():
    return {
        "registration": REGISTER,
        "checkpoint": core.REV,
        "train": TRAIN,
        "heads": HEADS,
        "arms": list(route.ARMS),
        "rows": K,
        "source": 5,
        "layers": [6, 12, 13],
        "slots": 3,
        "threads": 6,
        "host": "cpu",
        "dtype": "float32",
        "trainOnly": True,
        "timed": False,
    }


def load_native(path):
    from safetensors import safe_open

    for name, digest in core.HASHES.items():
        with (path / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Checkpoint mismatch " + name)
    cfg = json.loads((path / "config.json").read_text())
    mapping = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    needed = {
        k: v
        for k, v in mapping.items()
        if k.startswith(tuple(f"model.layers.{j}." for j in (6, 12, 13)))
    }
    weights = {}
    for shard in sorted(set(needed.values())):
        with safe_open(path / shard, framework="pt", device="cpu") as f:
            for key, name in needed.items():
                if name == shard:
                    weights[key] = f.get_tensor(key).float()
    if not weights or not all(torch.isfinite(v).all() for v in weights.values()):
        raise ValueError("Invalid tensors")
    return core.Dory(cfg, weights)


def params(raw, t):
    def at(key):
        return torch.as_tensor(raw[key][t])

    b = {k: at(k) for k in route.BRIDGE}
    memories = {
        mode: {k[len(mode) + 1 :]: at(k) for k in raw if k.startswith(mode + "_")}
        for mode in route.REVISIONS
    }
    return b, at("read"), memories


def discrete(bits, seal):
    return {"meta": expected(), "digest": seal, "bits": bits.tolist()}


@torch.no_grad()
def fold(net, h, raw, t, k=K):
    if (
        type(t) is not int
        or t not in range(8)
        or h.ndim != 5
        or tuple(h.shape[:-1]) != (8, 6, 2, 2)
    ):
        raise ValueError("Expected eight training groups")
    b, read, memories = params(raw, t)
    other = h[torch.arange(8) != t]
    bank = fit(net, other, torch.from_numpy(raw["labels"][t]), k=k)
    x = h[t].reshape(24, -1)
    record = route.run(net, x, bank, b, read, memories)
    # No edited data or alternate controls passed to the minimal route.
    e = route.assemble(x, memories["active"])
    tower = route.transform(net, e, bank, b, "positive")
    last = route.forward(net, tower["middle"])
    for name in (
        "pre",
        "delta",
        "choice",
        "signal",
        "h6",
        "middle",
        "query",
        "key",
        "weights",
        "h12",
        "h13",
    ):
        isolated = tower[name] if name in tower else last[name]
        if not torch.equal(isolated, record["positive_" + name]):
            raise ArithmeticError("Isolated route drifted")
    return {key: v.numpy() for key, v in record.items()}


def collect(path, dest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(dest.iterdir()):
        raise RuntimeError("Expected empty output and CPU")
    file = dest.parent / "heads.npz"
    if io.sha(file) != HEADS:
        raise ValueError("Training coefficients changed")
    with np.load(file, allow_pickle=False) as f:
        raw = dict(f)
    src = dest.parent.parent / "ladder-f86cbe711" / "out" / "recap.json"
    z = io.load(src, TRAIN)["states"]
    if z.shape != (3, 8, 5, 8, 3072) or z.dtype != np.float32:
        raise ValueError("Wrong training archive")
    h = torch.from_numpy(z[:, :, 0].copy().reshape(8, 6, 2, 2, 3072))
    del z
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    net = load_native(path)
    print("verified checkpoint and training sources", REGISTER, flush=True)
    results = []
    for t in range(8):
        results.append(fold(net, h, raw, t))
        print("verified fold", t, flush=True)
    out = {k: np.stack([f[k] for f in results]) for k in results[0]}
    file = dest / "trace.json"
    io.save(file, {**expected(), "torch": str(torch.__version__)}, out)
    with (dest / "decisions.json").open("x") as f:
        json.dump(
            discrete(out["bits"], io.sha(file)), f, sort_keys=True, allow_nan=False
        )
        f.write("\n")


if __name__ == "__main__":
    collect(Path(sys.argv[1]), Path(sys.argv[2]))
