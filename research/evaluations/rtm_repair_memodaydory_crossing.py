"""Measure whether directional writes change work beyond a residual-only shift."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_crossing_model import Crossing
from rtm_repair_memodaydory_crossing_policy import MODES
from test_repair_memodaydory_isolate_model import batch
from test_repair_memodaydory_suffix_model import readers

REG = "d8f67fdd8cbdd1f2c2c3e84fa05cbe69ebf59a93"
CASES = 48
SEED = 981301
ENDS = (6, 42, 43, 46, 47, 50)
TOLS = {"fp32": (torch.float32, 2e-5), "fp64": (torch.float64, 1e-12)}
KEYS = (
    "bits",
    "exit",
    "transfer",
    "point",
    "gate",
    "delta",
    "shadow",
    "shift",
    "signal",
    "h42",
)


def protocol():
    return {
        "registration": REG,
        "seed": SEED,
        "cases": CASES,
        "ends": list(ENDS),
        "shared": "case mod 4",
        "modes": list(MODES),
        "width": 9,
        "layers": [42, 46, 51],
        "cut": 0.25,
        "budget": 0.05,
        "offset": 0.4,
        "precision": {key: tol for key, (_, tol) in TOLS.items()},
        "source": "synthetic model, no labels",
    }


def fixture(i, dtype):
    rng = torch.Generator(device="cpu").manual_seed(SEED + i)
    ids, loc = batch()
    lut = torch.cat(
        [torch.zeros(1, dtype=torch.long), torch.randperm(31, generator=rng) + 1]
    )
    weight = torch.randn(18, generator=rng, dtype=torch.float64) * 0.28
    theta = torch.randn(9, generator=rng, dtype=torch.float64) * 0.31
    theta[-1] = 0.0
    base, _, _ = readers(dtype, ENDS[i % len(ENDS)])
    if ids.shape != (8, 12) or int(loc[:, 0].max()) + 1 != 9:
        raise ValueError("Unexpected synthetic padding")
    shared = torch.arange(4) == (i % 4)
    return Crossing(base.c, base.w), (
        lut[ids],
        loc,
        shared,
        weight.to(dtype),
        theta.to(dtype),
    )


def run(dtype, dense=False):
    if dense:
        from rtm_repair_memodaydory_crossing_check import forward
    records = []
    with patch.object(core, "YN", (1, 2)):
        for i in range(CASES):
            net, args = fixture(i, dtype)
            for mode in MODES:
                result = (
                    forward(net.c, net.w, *args, mode)
                    if dense
                    else net.crossing(*args, mode)
                )
                records.append(result)
    return {
        key: torch.stack(rows).reshape(CASES, len(MODES), *rows[0].shape).numpy()
        for key, rows in zip(KEYS, zip(*records, strict=True), strict=True)
    }


def collect(path):
    if path.exists() or path.with_suffix(".npz").exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    raw = {}
    for key, (dtype, _) in TOLS.items():
        raw.update({key + "_" + name: value for name, value in run(dtype).items()})
    io.save(
        path,
        {**protocol(), "numpy": np.__version__, "torch": str(torch.__version__)},
        raw,
    )


def audit(data, compact, dense, tol):
    if any(set(t) != set(KEYS) for t in (data, compact, dense)):
        raise ValueError("Unexpected trace keys")
    same = {}
    agreed = {}
    errors = {}
    for k in KEYS:
        a, b, c = (t[k] for t in (data, compact, dense))
        if (
            a.shape != b.shape
            or a.shape != c.shape
            or a.dtype != b.dtype
            or a.dtype != c.dtype
            or any(not np.isfinite(x).all() for x in (a, b, c))
        ):
            raise ValueError(f"Unexpected trace {k}")
        same[k] = bool(a.tobytes() == b.tobytes())
        if k in KEYS[:3]:
            agreed[k] = bool(np.array_equal(a, c))
            errors[k] = int(np.count_nonzero(a != c))
        else:
            agreed[k] = bool(np.allclose(a, c, atol=tol, rtol=tol))
            errors[k] = float(np.abs(a - c).max())
    return {
        "repeat": same,
        "dense": agreed,
        "errors": errors,
        "validated": all(same.values()) and all(agreed.values()),
    }


def score(path, digest):
    import rtm_repair_memodaydory_crossing_effect as summary

    raw = io.load(path, digest)
    meta = json.loads(path.read_text())
    if (
        any(meta.get(k) != v for k, v in protocol().items())
        or tuple(summary.MODES) != MODES
        or summary.WIDTH != protocol()["width"]
    ):
        raise ValueError("Wrong synthetic protocol")
    reports = {}
    for name, (dtype, tol) in TOLS.items():
        data = {k: raw.pop(name + "_" + k) for k in KEYS}
        checks = audit(data, run(dtype), run(dtype, dense=True), tol)
        learn = data["delta"][:, 0]
        g = np.repeat(data["gate"][:, 0], 2, axis=-1)
        written = np.any(learn != 0, axis=-1)
        counts = {
            "directional": int((written & (g != 0)).sum()),
            "rule": int((written & (g == 0)).sum()),
        }
        reports[name] = {
            "audit": checks,
            "writes": counts,
            "effect": summary.effect(data),
        }
    if raw:
        raise ValueError("Unexpected archive arrays")
    return {
        "seal": digest,
        "registration": REG,
        "reports": reports,
        "keep": all(
            x["audit"]["validated"] and x["effect"]["workCandidate"]
            for x in reports.values()
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("collect", "score"))
    p.add_argument("path", type=Path)
    p.add_argument("--seal")
    args = p.parse_args()
    if (args.stage == "score") != bool(args.seal):
        p.error("Seal required for scoring only")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "collect":
        collect(args.path)
    else:
        print(json.dumps(score(args.path, args.seal), sort_keys=True, allow_nan=False))
