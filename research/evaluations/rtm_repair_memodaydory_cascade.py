"""Frozen synthetic probe for relay decisions after four additional Dory layers."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_cascade_model import MODES, Cascade
from test_repair_memodaydory_isolate_model import batch
from test_repair_memodaydory_suffix_model import readers

REG = "e2911c0528bcaba8ba90135390e9a9cfebd304a3"
ENDS = (6, 42, 43, 46, 47, 50)
SEED = 981101
CASES = 24
KEYS = ("bits", "exit", "transfer", "point", "gate", "delta")
TOLS = {"fp32": (torch.float32, 2e-5), "fp64": (torch.float64, 1e-12)}


def fixture(i, dtype):
    rng = torch.Generator().manual_seed(SEED + i)
    ids, loc = batch()
    lut = torch.cat(
        [torch.zeros(1, dtype=torch.long), torch.randperm(31, generator=rng) + 1]
    )
    weight = torch.randn(18, dtype=torch.float64, generator=rng) * 0.28
    theta = torch.randn(9, dtype=torch.float64, generator=rng) * 0.31
    theta[-1] = 0
    net = readers(dtype, ENDS[i % len(ENDS)])[0]
    return Cascade(net.c, net.w), (lut[ids], loc, weight.to(dtype), theta.to(dtype))


def run(dtype, *, dense=False):
    records = []
    if dense:
        from rtm_repair_memodaydory_cascade_check import forward
    with patch.object(core, "YN", (1, 2)):
        for i in range(CASES):
            net, args = fixture(i, dtype)
            for mode in MODES:
                if dense:
                    result = forward(net.c, net.w, *args, mode)
                else:
                    result = net.cascade(*args, mode)
                records.append(result)
    return {
        key: torch.stack(items).reshape(CASES, len(MODES), *items[0].shape).numpy()
        for key, items in zip(KEYS, zip(*records, strict=True), strict=True)
    }


def collect(path):
    if path.exists() or path.with_suffix(".npz").exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    data = {}
    for name, (dtype, _) in TOLS.items():
        data.update({name + "_" + k: v for k, v in run(dtype).items()})
    io.save(
        path,
        {
            "registration": REG,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "seed": SEED,
            "cases": CASES,
            "ends": list(ENDS),
            "modes": list(MODES),
            "classification": "synthetic, no ground truth",
        },
        data,
    )


def summarize(data, repeat, oracle, tol):
    if set(data) != set(KEYS):
        raise ValueError("Invalid keys")
    same = {}
    close = {}
    errors = {}
    for k in KEYS:
        a, b, c = data[k], repeat[k], oracle[k]
        if (
            a.shape != b.shape
            or a.dtype != b.dtype
            or a.shape != c.shape
            or a.dtype != c.dtype
            or not np.isfinite(a).all()
        ):
            raise ValueError("Incompatible response")
        same[k] = a.tobytes() == b.tobytes()
        if k in KEYS[:3]:
            close[k] = np.array_equal(a, c)
            errors[k] = int(np.count_nonzero(a != c))
        else:
            close[k] = bool(np.allclose(a, c, rtol=tol, atol=tol))
            errors[k] = float(np.max(np.abs(a - c)))
    bits, exits, sent, gates, delta = (
        data[k] for k in ("bits", "exit", "transfer", "gate", "delta")
    )
    if not np.isin(exits, [42, 46, 51]).all():
        raise ValueError("Unknown exit")
    stats = {}
    learned = MODES.index("learned")
    work = (exits - 42).sum((0, 2))
    for j, arm in enumerate(MODES):
        stats[arm] = {
            "exit_rows": [int((exits[:, j] == x).sum()) for x in (42, 46, 51)],
            "transfers": [
                int(((exits[:, j] == x) & sent[:, j]).sum()) for x in (42, 46, 51)
            ],
            "batches_with_suffix": int(np.any(exits[:, j] > 42, axis=1).sum()),
            "batches_with_final": int(np.any(exits[:, j] > 46, axis=1).sum()),
            "row_layers": int(work[j]),
        }
    differences = {}
    shared = True
    for arm in ("plain", "direct", "reverse"):
        j = MODES.index(arm)
        a, b = exits[:, learned], exits[:, j]
        if not (
            np.array_equal(a == 42, b == 42)
            and np.array_equal(gates[:, learned], gates[:, j])
        ):
            shared = False
        earlier = (a == 46) & (b == 51)
        later = (b == 46) & (a == 51)
        differences[arm] = {
            "earlier": np.argwhere(earlier).tolist(),
            "later": np.argwhere(later).tolist(),
            "answers_changed": np.argwhere(bits[:, learned] != bits[:, j]).tolist(),
            "row_layer_difference": int(work[learned] - work[j]),
        }
    controls = bool(
        np.array_equal(delta[:, learned], -delta[:, MODES.index("reverse")])
        and not gates[:, MODES.index("zero")].any()
        and not delta[
            :, [MODES.index(arm) for arm in ("plain", "direct", "zero")]
        ].any()
        and not (sent & (exits == 51)).any()
    )
    ok = all(same.values()) and all(close.values()) and shared and controls
    plain = differences["plain"]
    return {
        "validated": ok,
        "reproduced": same,
        "agrees": close,
        "errors": errors,
        "shared_first_cut": shared,
        "controls": controls,
        "paths": stats,
        "relative_to": differences,
        "exit_effect": bool(plain["earlier"] or plain["later"]),
        "less_work": all(
            differences[k]["row_layer_difference"] < 0 for k in ("plain", "direct")
        ),
    }


def score(path, digest):
    raw = io.load(path, digest)
    if json.loads(path.read_text())["registration"] != REG:
        raise ValueError("Unexpected registration")
    reports = {}
    for name, (dtype, tol) in TOLS.items():
        data = {k: raw.pop(name + "_" + k) for k in KEYS}
        reports[name] = summarize(data, run(dtype), run(dtype, dense=True), tol)
    if raw:
        raise ValueError("Extra arrays")
    return {
        "registration": REG,
        "seal": digest,
        "reports": reports,
        "keep": all(v["validated"] and v["less_work"] for v in reports.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "score"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == "collect":
        collect(args.path)
    else:
        print(
            json.dumps(
                score(args.path, args.sha), sort_keys=True, indent=2, allow_nan=False
            )
        )
