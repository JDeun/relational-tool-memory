"""Row-local signed effect readouts from the frozen sparse trial. No labels."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_switch_pass as job

REGISTER = "144214309b343262bdb16acba7b7963190dcdb8e"
SOURCE = "rtm-dory2-switch-b8340efd1"
FROZEN = "8c9ea4f41460e18e9d48df6a47a0ab48cfbbffcf54a2d3d400dfab258b403a20"
DIRECTIONS = (
    "positive",
    "zero",
    "reverse",
    "tangent",
    "slotsOnly",
    "selfOnly",
    "fixedQ",
    "fixedK",
    "fixedBoth",
    "virtual",
    "folded",
    "common",
    "symmetric",
    "layer6",
    "layer12",
    "layer13",
)


def contrast(z, w):
    a = z["scores"]
    if (
        a.ndim != 3
        or a.shape[1] != len(job.route.ARMS)
        or a.dtype != np.float64
        or not np.isfinite(a).all()
    ):
        raise ValueError("Invalid score panel")

    def get(name):
        return a[:, job.route.ARMS.index(name)]

    base = get("zero")
    signal = {k: get(k) - base for k in DIRECTIONS[:11]}
    signal["zero"] = base
    signal["common"] = get("common") - get("commonZero")
    signal["symmetric"] = get("positive") - get("reverse")
    for layer in (6, 12, 13):
        key = f"_h{layer}"
        pos, zero = z["positive" + key], z["zero" + key]
        if (
            pos.shape != zero.shape
            or pos.dtype != np.float32
            or zero.dtype != np.float32
        ):
            raise ValueError("Inconsistent endpoint")
        if layer == 6:
            pos, zero = pos[:, :, 2], zero[:, :, 2]
        if (
            pos.shape[:2] != base.shape
            or w.shape != (len(pos), pos.shape[-1])
            or w.dtype != np.float64
        ):
            raise ValueError("Wrong dimensions")
        signal[f"layer{layer}"] = np.einsum(
            "tnh,th->tn", pos.astype(float) - zero.astype(float), w
        )
    out = np.stack([signal[k] for k in DIRECTIONS], axis=1)
    if not np.isfinite(out).all():
        raise ArithmeticError("Invalid contrast")
    return out


def load(root):
    folder = root / SOURCE
    if job.io.sha(folder / "heads.npz") != job.HEADS:
        raise ValueError("Changed readout weights")
    with np.load(folder / "heads.npz", allow_pickle=False) as file:
        w = file["read"]
    z = job.io.load(folder / "trace.json", FROZEN)
    if z["scores"].shape != (8, len(job.route.ARMS), 24):
        raise ValueError("Wrong cohort")
    return contrast(z, w)


def output(bits):
    if bits.shape != (8, len(DIRECTIONS), 24) or bits.dtype != np.bool_:
        raise ValueError("Expected binary predictions")
    return {
        "registration": REGISTER,
        "trace": FROZEN,
        "heads": job.HEADS,
        "paths": list(DIRECTIONS),
        "bits": bits.tolist(),
    }


def run(folder):
    path = folder / "predictions.json"
    if path.exists():
        raise FileExistsError(path)
    values = load(folder.parent)
    with path.open("x") as f:
        json.dump(output(values > 0), f, allow_nan=False, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
