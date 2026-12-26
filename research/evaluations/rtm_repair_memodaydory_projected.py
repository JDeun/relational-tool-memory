"""Test direct, five-dot-product equivalents of immediate internal readouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_endpoint as early
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_projected_check import verify
from rtm_repair_memodaydory_projected_model import projected
from rtm_repair_memodaydory_recall import archive
from rtm_repair_memodaydory_recall_model import _write

META = {
    "registration": "0427a1196c84b6f9dc13fa903462ee686a7a6042",
    "witness": early.SOURCE,
    "baseline": "24d1d771d5eed2f2b8de646d0b6b47903bc66bab3a1a1ac5af6b0058511f0401",
    "modes": ["zero", "learned", "reverse"],
    "threshold": 0.25,
    "readout": "unit linear, after capped correction",
    "fixedFallback": [2, 8],
}


def inputs():
    hidden, _, ref, _ = archive()
    fitted, reference, _, full, widths = early.sources()
    if not np.array_equal(ref, reference):
        raise ValueError("Invalid alignment")
    return hidden, ref, fitted, full, widths


@torch.no_grad()
def read(h, theta, z, dtype):
    x = torch.as_tensor(h, dtype=dtype).flatten(0, 1)
    w = torch.as_tensor(theta, dtype=dtype)
    scores = torch.as_tensor(z, dtype=dtype)
    g = torch.where(scores.abs() >= 0.25, scores.clamp(-1, 1), 0.0)
    direct = []
    edited = []
    for gate in (torch.zeros_like(g), g, -g):
        direct.append(projected(x, w, gate))
        state = x + _write(x, gate)
        edited.append(F.normalize(state, dim=-1, eps=1e-12) @ w[:-1] + w[-1])
    return tuple(
        torch.stack(values).reshape(3, -1, 2).numpy() for values in (direct, edited)
    )


def decisions(values, full, widths):
    if (
        values.ndim != 3
        or values.shape[0] != 3
        or values.shape[2] != 2
        or not values.shape[1]
        or values.shape[1] % 4
        or not np.isfinite(values).all()
        or full.shape != (2, *values.shape[1:])
        or not np.isfinite(full).all()
        or widths.shape != (values.shape[1] // 4, 8)
        or widths.dtype != np.int64
        or not ((widths > 0) & (widths <= 2**20)).all()
    ):
        raise ValueError("Malformed early scores or widths")
    stop = np.abs(values) >= 0.25
    pred = np.where(stop[None], values[None] > 0, full[:, None] > 0)
    keep = (~stop).reshape(3, -1, 8).sum(axis=-1)
    return stop, pred, (8 * 43 + 9 * keep) * widths.max(axis=1)


def capture():
    h, ref, fitted, full, widths = inputs()
    raw = {"ref": ref}
    for dtype in (torch.float64, torch.float32):
        tag = "64" if dtype == torch.float64 else "32"
        paths = []
        for j in range(3):
            selected = ref[:, 0] == j
            if not np.array_equal(
                np.flatnonzero(selected), np.arange(32 * j, 32 * j + 32)
            ):
                raise ValueError("Wrong panel")
            paths.append(
                read(
                    h[selected], fitted[f"orientation{j}"], fitted["z"][selected], dtype
                )
            )
        raw["direct" + tag], raw["edited" + tag] = [
            np.concatenate(t, axis=1) for t in zip(*paths, strict=True)
        ]
    raw["stop"], raw["pred"], raw["work"] = decisions(raw["direct64"], full, widths)
    return raw


def diff(a, b):
    if not np.isfinite(a).all() or not np.isfinite(b).all() or a.shape != b.shape:
        raise ValueError("Invalid comparison")
    mask = np.abs(a) >= 0.25
    cut = np.abs(b) >= 0.25
    return {
        "maxAbs": np.abs(a - b).max(axis=(1, 2)).tolist(),
        "sign": ((a > 0) != (b > 0)).sum(axis=(1, 2)).tolist(),
        "threshold": (mask != cut).sum(axis=(1, 2)).tolist(),
    }


def score(path, digest):
    raw = io.load(path, digest)
    meta = json.loads(path.read_text())
    if any(meta.get(k) != v for k, v in META.items()):
        raise ValueError("Unexpected protocol")
    h, ref, fitted, full, widths = inputs()
    baseline = io.load(
        io.ROOT / "rtm-dory2-endpoint-efa6eef5a/endpoint.json", META["baseline"]
    )
    stop, pred, work = raw["stop"], raw["pred"], raw["work"]
    if not (
        np.array_equal(ref, raw["ref"])
        and np.array_equal(stop[0], baseline["stop"][4])
        and np.array_equal(pred[:, 0], baseline["pred"][:, 4])
    ):
        raise ValueError("Unexpected new baseline")
    errors = []
    for j in range(3):
        selected = ref[:, 0] == j
        for key in ("direct64", "edited64"):
            errors.append(
                verify(
                    h[selected],
                    fitted[f"orientation{j}"],
                    fitted["z"][selected],
                    raw[key][:, selected],
                )
            )
    gap = diff(raw["direct64"], raw["edited64"])
    np.testing.assert_allclose(raw["direct64"], raw["edited64"], rtol=2e-11, atol=2e-11)
    if any(gap["sign"] + gap["threshold"]):
        raise ArithmeticError("Decision mismatch")
    for mode in range(3):
        for b, lengths in enumerate(widths):
            live = 0
            for i in range(4 * b, 4 * b + 4):
                for s in range(2):
                    value = raw["edited64"][mode, i, s]
                    use = abs(value) >= 0.25
                    live += int(not use)
                    expected = value > 0 if use else full[:, i, s] > 0
                    if (
                        stop[mode, i, s] != use
                        or not (pred[:, mode, i, s] == expected).all()
                    ):
                        raise ValueError("Inconsistent decision")
            if work[mode, b] != max(lengths) * sum(
                8 if i < 43 else live for i in range(52)
            ):
                raise ValueError("Incorrect work estimate")
    yes = np.concatenate(
        [
            early.prior.base.targets(seed)[0].reshape(32, 2)
            for _, seed, _ in early.prior.base.SOURCES
        ]
    )
    return {
        "seal": digest,
        "independentMax": float(max(errors)),
        "double": gap,
        "single": diff(raw["direct32"], raw["edited32"]),
        "directPrecision": diff(raw["direct64"], raw["direct32"]),
        "editedPrecision": diff(raw["edited64"], raw["edited32"]),
        "vsZero": diff(raw["direct64"], np.repeat(raw["direct64"][:1], 3, axis=0)),
        "stop": stop.sum((1, 2)).tolist(),
        "newStops": (stop & ~stop[0]).sum((1, 2)).tolist(),
        "newDeferrals": (stop[0] & ~stop).sum((1, 2)).tolist(),
        "all": early.metrics(pred, yes, ref[:, 3] >= 0),
        "panels": [early.metrics(pred, yes, ref[:, 0] == j) for j in range(3)],
        "work": work.sum(1).tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--seal")
    args = p.parse_args()
    torch.set_num_threads(1)
    path = args.folder / "projected.json"
    if args.seal:
        print(json.dumps(score(path, args.seal), allow_nan=False, sort_keys=True))
    else:
        io.save(path, META, capture())
