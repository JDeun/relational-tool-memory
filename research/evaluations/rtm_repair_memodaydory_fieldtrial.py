"""Seal CPU attention measurements for a synthetic partition of each report."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import torch
from rtm_repair_memodaydory_field import transport
from rtm_repair_memodaydory_route import redistribute

REG = "4e1dfe050e4d7b462cbe1ff40278ac4a7e1c707f"
SEED = 977801
POLICY = ("other", "balanced", "target", "mixed")


def fixtures():
    rng = np.random.default_rng(SEED)
    # Each report contains one short and one long field, in reverse length
    # order on the other side. The ranges cover each body without gaps.
    for groups, width, n in product((1, 2), (3, 8), (2, 3)):
        shapes = ((2, 4, 19, width), (2, groups, 19, width), (2, groups, 19, width))
        xyz = [rng.normal(size=s) for s in shapes]
        fields = [[[1, 1], [8, 10]], [[2, 4], [11, 11]], [[5, 6], [12, 13]]][:n]
        spans = torch.tensor(fields, dtype=torch.long).repeat(2, 1, 1, 1)
        spans[1] = spans[1].flip(1)
        last = torch.tensor([15, 17], dtype=torch.long)
        for dtype in (torch.float32, torch.float64):
            q, k, v = (torch.tensor(x, dtype=dtype) for x in xyz)
            for policy in POLICY:
                if policy == "mixed":
                    shares = torch.linspace(0.125, 0.875, n, dtype=dtype)
                    alpha = torch.stack([shares, 1 - shares])
                else:
                    alpha = torch.full((2, n), POLICY.index(policy) / 2, dtype=dtype)
                yield policy, (q, k, v, spans, last, alpha)


def rolled(spans):
    out = spans.clone()
    out[:, :, 1] = spans[:, :, 1].roll(1, 1)
    return out


def whole(spans):
    return torch.stack([spans[:, 0, :, 0], spans[:, -1, :, 1]], -1)


def read(q, k, v, last):
    g = q.size(1) // k.size(1)
    x = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(g, 1), v.repeat_interleave(g, 1), is_causal=True
    )
    return x[torch.arange(len(last)), :, last]


@torch.no_grad()
def record(policy, args):
    q, k, v, spans, last, alpha = args
    original = read(q, k, v, last)
    change, mass = transport(*args)
    shifted, _ = transport(q, k, v, rolled(spans), last, alpha)
    # The mixed shares average 1/2. Compare to a balanced whole report,
    # but restrict the common-share identity to the first three policies.
    full, _ = redistribute(
        q, k, v, whole(spans), last, "balanced" if policy == "mixed" else policy
    )
    again = read(q, k, v, last)
    return {
        k: v.numpy()
        for k, v in (
            ("mass", mass),
            ("change", change),
            ("rolled", shifted),
            ("whole", full),
            ("original", original),
            ("restored", again),
        )
    }


def metadata():
    return {
        "registration": REG,
        "seed": SEED,
        "groups": [1, 2],
        "width": [3, 8],
        "fields": [2, 3],
        "policy": list(POLICY),
        "dtypes": ["float32", "float64"],
        "synthetic": True,
        "cases": 64,
    }


def freeze(folder):
    torch.set_num_threads(1)
    path = folder / "field.json"
    if path.exists() or path.with_suffix(".npz").exists():
        raise FileExistsError(path)
    raw = {}
    for i, (policy, args) in enumerate(fixtures()):
        for k, x in record(policy, args).items():
            raw[f"{i}_{k}"] = x
    io.save(
        path,
        {**metadata(), "numpy": np.__version__, "torch": str(torch.__version__)},
        raw,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    freeze(p.parse_args().folder)
