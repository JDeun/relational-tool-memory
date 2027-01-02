"""Synthetic counterexamples for history and terminal endpoint contraction."""

import argparse
import json
from fractions import Fraction
from itertools import product
from math import log
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import torch
from rtm_repair_memodaydory_contrast_model import correction
from rtm_repair_memodaydory_model import Dory, parallel, recurrent

REG = "ebf353a222aff5518f694f03c954e4066fc4dd32"
INFO = {
    "registration": REG,
    "parameters": ["a", "b", "k"],
    "columns": ["original", "before", "after", "limited"],
    "dtype": "float64",
    "initial": [1, -1, 1, 1],
}


def history(backend):
    q = torch.ones(4, 2, 1, 1, dtype=torch.float64)
    key = torch.ones(4, 2, 3, 1, 1, dtype=q.dtype)
    v = torch.zeros_like(key)
    v[:, 0] = torch.tensor(INFO["initial"], dtype=q.dtype).reshape(-1, 1, 1, 1)
    beta = torch.full(key.shape[:-1], 0.5, dtype=q.dtype)
    g = torch.full(q.shape[:-1], -log(2), dtype=q.dtype)
    return backend(q, key, v, g, beta)[:, :, 0, 0]


def _move(x):
    delta, diag = correction(x, x[:, 2], "always")
    return x - delta, diag[:, 3] > diag[:, 2]


def decisions(params, k):
    if type(k) is not int or k not in (-1, 0, 1):
        raise ValueError("Expected a signed unit coefficient or zero")
    cfg = {
        "model_type": "dory2",
        "hidden_act": "relu2",
        "loop_input_mixing": True,
        "n_input_layers": 0,
        "n_recurrent_layers": 0,
        "n_output_layers": 1,
        "layer_types": ["mlp"],
        "rms_norm_eps": 1e-6,
    }
    key = "model.layers.0."
    weights = {
        key + "norm.weight": torch.ones(3, dtype=torch.float64),
        key + "mixer.up_proj.weight": torch.tensor(
            [[0, 1, 0], [0, -1, 0]], dtype=torch.float64
        ),
        key + "mixer.down_proj.weight": torch.tensor(
            [[0, 0], [0, 0], [k, k]], dtype=torch.float64
        ),
    }
    net = Dory(cfg, weights)
    x = torch.tensor(
        [[1, sign * a / 1024, b / 4096] for a, b in params for sign in (1, -1)],
        dtype=torch.float64,
    )

    def last(state):
        return net.layer(state[:, None], 0)[:, 0]

    def read(state):
        return net.norm(state)[:, 2] > 0

    y = last(x)
    contracted, limited = _move(x)
    pooled, _ = _move(y)
    bits = torch.stack((read(y), read(last(contracted)), read(pooled), limited), 1)
    if not torch.equal(bits[::2], bits[1::2]):
        raise ArithmeticError("Asymmetric paired outputs")
    return bits[::2].to(torch.int8).numpy()


def panel():
    params = list(product(range(129), range(-16, 17)))
    return {
        "params": np.asarray(
            [(a, b, k) for k in (-1, 0, 1) for a, b in params], np.int16
        ),
        "bits": np.concatenate([decisions(params, k) for k in (-1, 0, 1)]),
        "history": (history(parallel) > 0).to(torch.int8).numpy(),
    }


def grid(folder, digest):
    from rtm_repair_memodaydory_tailmergecheck import verify

    path = folder / "tailmerge.json"
    raw = io.load(path, digest)
    meta = json.loads(path.read_text())
    data = panel()
    if (
        {k: v for k, v in meta.items() if k != "raw"} != INFO
        or set(data) != set(raw)
        or any(
            v.dtype != raw[k].dtype or not np.array_equal(v, raw[k])
            for k, v in data.items()
        )
    ):
        raise ValueError("Synthetic capture did not reproduce")
    bits = raw["bits"]
    exact = np.asarray([verify(*abc) for abc in raw["params"].tolist()], np.int8)
    if bits.shape != (12771, 4) or not np.array_equal(bits, exact):
        raise ArithmeticError("Disagreement with exact sign test")
    factor = 1 - Fraction(500000, 1000001)
    first = 1 - factor**3
    final = first * factor**3 / 2
    expected = torch.tensor(
        [[float(i * first), float(i * final)] for i in INFO["initial"]],
        dtype=torch.float64,
    )
    for fn in (parallel, recurrent):
        torch.testing.assert_close(history(fn), expected, rtol=0, atol=1e-12)
    before = bits[:, 1].astype(bool)
    original = bits[:, 0].astype(bool)
    limited = bits[:, 3].astype(bool)

    def changes(mask):
        return {
            "count": int(mask.sum()),
            "toYes": int((mask & ~original & before).sum()),
            "toNo": int((mask & original & ~before).sum()),
            "postChanges": int((mask & (bits[:, 2] != bits[:, 0])).sum()),
        }

    return {
        "registration": REG,
        "seal": digest,
        "verified": True,
        "gdpFinalMagnitude": str(final),
        "gdpFinalPositive": raw["history"][:, 1].tolist(),
        "all": changes(limited | ~limited),
        "limited": changes(limited),
        "midpoint": changes(~limited),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("capture", "grid"):
        a = sub.add_parser(name)
        a.add_argument("folder", type=Path)
        if name == "grid":
            a.add_argument("seal")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.cmd == "capture":
        io.save(args.folder / "tailmerge.json", INFO, panel())
    else:
        print(json.dumps(grid(args.folder, args.seal), sort_keys=True, allow_nan=False))
