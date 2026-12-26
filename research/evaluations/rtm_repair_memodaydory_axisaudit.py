"""Seal monotone predictions before checking against integer witnesses."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_axis as axis

REG = "bb1f0aa9e6779b0d4fce39c5c4c84df8285473c0"
META = {
    "registration": REG,
    "order": list(axis.PATHS),
    "bitOrder": "big",
    "gainOrder": ["immediate", "delayed", "final"],
    "tiePositive": False,
    "patterns": 4096,
}
ROOT = io.ROOT / "rtm-dory2-axis-bb1f0aa9e"


def capture(folder):
    bits = axis.patterns()
    table = axis.possible(bits, np.ones_like(bits))
    io.save(
        folder / "axis.json",
        META,
        {"bits": bits, "orders": axis.ranks(), "possible": table},
    )


def verify(folder, seal):
    from rtm_repair_memodaydory_axischeck import witness

    path = folder / "axis.json"
    raw = io.load(path, seal)
    meta = json.loads(path.read_text())
    if {k: v for k, v in meta.items() if k != "raw"} != META or set(raw) != {
        "bits",
        "orders",
        "possible",
    }:
        raise ValueError("Wrong prediction archive")
    bits, order, table = raw["bits"], raw["orders"], raw["possible"]
    witness_order, expected = witness()
    if (
        bits.shape != (4096, 6, 2)
        or bits.dtype != np.bool_
        or order.dtype != np.int64
        or table.dtype != np.bool_
        or not np.array_equal(order, witness_order)
        or not np.array_equal(table, expected)
    ):
        raise ValueError("Inconsistent axis witness grid")
    indexes = (
        np.packbits(
            np.pad(bits.reshape(4096, 12), ((0, 0), (4, 0))), axis=1, bitorder="big"
        )
        .view(">u2")
        .ravel()
    )
    if not np.array_equal(indexes, np.arange(4096)) or not np.array_equal(
        table, axis.possible(bits, np.ones_like(bits))
    ):
        raise ValueError("Changed prediction order")
    for (a, b, c), n in zip(order, table.sum(0), strict=True):
        m = len({0, c, a, -a, b, -b})
        if n != 2 * (m + 1) ** 2 - 4:
            raise ArithmeticError("Threshold count mismatch")
    return order, table


def grid(folder, seal):
    order, table = verify(folder, seal)
    # Marginal projections count distinct observed strings, not all completions.
    bits = axis.patterns()
    count = {}
    for k, idx in axis.SUBSETS.items():
        keep = np.zeros_like(bits)
        keep[:, list(idx)] = True
        ok = axis.possible(bits, keep)
        masked = bits[:, list(idx)].reshape(4096, -1)
        pm, inverse = np.unique(masked, axis=0, return_inverse=True)
        group = np.zeros((len(pm), len(order)), bool)
        np.logical_or.at(group, inverse.ravel(), table)
        if not np.array_equal(group[inverse.ravel()], ok):
            raise ArithmeticError("Partial observation grid mismatch")
        count[k] = {"patterns": len(pm), "feasible": int(group.any(1).sum())}
    return {
        "registration": REG,
        "seal": seal,
        "verified": True,
        "ranks": order.tolist(),
        "byOrder": table.sum(0).tolist(),
        "subsets": count,
    }


def physical(folder, seal, grid_digest):
    saved, check, detail = [
        json.loads((folder / name).read_text())
        for name in ("scores.json", "check.json", "detail.json")
    ]
    if (
        check.get("seal") != seal
        or detail.get("seal") != seal
        or check.get("reproduced") is not True
        or any(check.get(k) != v for k, v in saved.items())
    ):
        raise ValueError("Need verified Dory results")
    if json.loads((ROOT / "grid.json").read_text()) != grid(ROOT, grid_digest):
        raise ValueError("Unverified synthetic witness grid")
    from rtm_repair_memodaydory_holdback_score import report

    if (
        json.loads(json.dumps(report("detail", folder, seal), allow_nan=False))
        != detail
    ):
        raise ValueError("Need completed holdback replay")
    order, table = verify(ROOT, grid_digest)
    raw = io.load(folder / "holdback.json", seal)
    return {
        "registration": REG,
        "seal": seal,
        "gridSeal": grid_digest,
        "paths": list(axis.PATHS),
        "verified": True,
        "subsets": axis.describe(raw["scores"], order, table),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("capture", "grid", "physical"):
        p = sub.add_parser(name)
        p.add_argument("folder", type=Path)
        if name != "capture":
            p.add_argument("digest")
        if name == "physical":
            p.add_argument("grid_digest")
    a = parser.parse_args()
    if a.command == "capture":
        capture(a.folder)
    else:
        out = (
            grid(a.folder, a.digest)
            if a.command == "grid"
            else physical(a.folder, a.digest, a.grid_digest)
        )
        print(json.dumps(out, sort_keys=True, allow_nan=False))
