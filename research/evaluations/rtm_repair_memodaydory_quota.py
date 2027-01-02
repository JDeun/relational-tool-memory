"""How far can the binary early write move at a fixed comparator floor?"""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io

REG = "7885eb40a180db16d830922d60753e76222580c4"
ROOT = io.ROOT / "rtm-dory2-quota-7885eb40a"
GROUPS = ("all", "quota", "exchange")
COLUMNS = (
    "count",
    "maxHits",
    "maxLead",
    "wins",
    "ties",
    "atLeastObserved",
    "leadAtLeastObserved",
    "minLead",
    "minHits",
    "sumHits",
    "sumLead",
)
META = {
    "registration": REG,
    "groups": list(GROUPS),
    "columns": list(COLUMNS),
    "seed": 980003,
    "panels": 24,
    "order": "ties,placement,matched,ceiling,20 integer panels",
    "arms": [9, 11, 12, 13, 14, 15],
}


def synthetic():
    """Integer fixtures without model scores, questions or labels."""
    rng = np.random.Generator(np.random.PCG64(META["seed"]))
    n = META["panels"]
    cells = np.full((n, 2, 16, 6), 2, np.int64)
    actual = np.tile(np.arange(16) < 12, (n, 1))
    floors = np.full(n, 32, np.int64)
    # The two alternating preferences are exactly reversed within each type.
    for i in (1, 2, 3):
        cells[i, 1, :, 0] = np.where(np.arange(16) % 4 < 2, 4, 0)
        cells[i, 0, :, 0] = 4 - cells[i, 1, :, 0]
    cells[2, :, :, 1] = cells[2, :, :, 0]
    floors[3] = 64
    for i in range(4, n):
        cells[i] = rng.integers(0, 5, size=(2, 16, 6))
        actual[i] = False
        for k in range(2):
            actual[i, 2 * rng.permutation(8)[:6] + k] = True
        floors[i] = rng.integers(0, 65)
    return {"cells": cells, "actual": actual, "floors": floors}


def _closed(cells, mask, result):
    always, never = (int(cells[i, :, 0].sum()) for i in (1, 0))
    delta = (cells[1, :, 0] - cells[0, :, 0]).reshape(8, 2)
    sorted_delta = np.sort(delta, axis=0)
    seen = never + int(delta.ravel()[mask].sum())
    exchange = [
        seen + int(delta[add, j] - delta[remove, j])
        for j in range(2)
        for add in range(8)
        if not mask[2 * add + j]
        for remove in range(8)
        if mask[2 * remove + j]
    ]
    for name, count, low, high, total in (
        (
            "all",
            65536,
            never + np.minimum(0, delta).sum(),
            never + np.maximum(0, delta).sum(),
            32768 * (always + never),
        ),
        (
            "quota",
            784,
            never + sorted_delta[:6].sum(),
            never + sorted_delta[2:].sum(),
            196 * (never + 3 * always),
        ),
        ("exchange", 24, min(exchange), max(exchange), sum(exchange)),
    ):
        group = result[name]
        if (group["count"], group["minHits"], group["maxHits"], group["sumHits"]) != (
            count,
            low,
            high,
            total,
        ):
            raise ArithmeticError("Closed form and enumeration disagree")


def enumerate_masks(cells, actual, floor):
    """All tied bilingual choices, without exporting any winning assignment."""
    if (
        not isinstance(cells, np.ndarray)
        or cells.dtype != np.int64
        or cells.shape != (2, 16, 6)
        or cells.min() < 0
        or cells.max() > 4
        or not isinstance(actual, np.ndarray)
        or actual.dtype != np.bool_
        or actual.shape != (16,)
        or not (actual.reshape(8, 2).sum(0) == 6).all()
        or type(floor) is not int
        or not 0 <= floor <= 64
    ):
        raise ValueError("Invalid paired controls or quota")
    masks = np.arange(1 << 16)[:, None] >> np.arange(16) & 1
    quota = (masks.reshape(-1, 8, 2).sum(1) == 6).all(1)
    exchange = quota & ((masks != actual).sum(1) == 2)
    totals = cells[0].sum(0) + masks @ (cells[1] - cells[0])
    hits = totals[:, 0]
    leads = hits - np.maximum(floor, totals[:, 1:].max(1))
    ix = int(actual @ (1 << np.arange(16)))
    seen = np.where(actual[:, None], cells[1], cells[0]).sum(0)
    if not np.array_equal(totals[ix], seen):
        raise ArithmeticError("Inconsistent observed choice")
    result = {}
    for name, subset in zip(GROUPS, (slice(None), quota, exchange), strict=True):
        h, d = hits[subset], leads[subset]
        values = (
            len(h),
            h.max(),
            d.max(),
            (d > 0).sum(),
            (d == 0).sum(),
            (h >= hits[ix]).sum(),
            (d >= leads[ix]).sum(),
            d.min(),
            h.min(),
            h.sum(),
            d.sum(),
        )
        result[name] = dict(zip(COLUMNS, map(int, values), strict=True))
    _closed(cells, actual, result)
    return result


def independent(cells, actual, floor):
    from rtm_repair_memodaydory_quota_check import check

    return check(*cells.tolist(), actual.tolist(), floor)


def _array(d):
    return np.array([[d[k][c] for c in COLUMNS] for k in GROUPS], np.int64)


def capture(folder):
    fixtures = synthetic()
    counts = np.stack(
        [
            _array(enumerate_masks(c, m, int(b)))
            for c, m, b in zip(
                fixtures["cells"], fixtures["actual"], fixtures["floors"], strict=True
            )
        ]
    )
    io.save(folder / "quota.json", META, {**fixtures, "counts": counts})


def grid(folder, seal):
    path = folder / "quota.json"
    raw = io.load(path, seal)
    if (
        json.loads(path.read_text())
        != {**META, "raw": io.sha(path.with_suffix(".npz"))}
        or set(raw) != {"cells", "actual", "floors", "counts"}
        or raw["counts"].dtype != np.int64
        or raw["counts"].shape != (META["panels"], 3, len(COLUMNS))
    ):
        raise ValueError("Changed combinatorial audit")
    for name, target in synthetic().items():
        np.testing.assert_array_equal(raw[name], target, strict=True)
    for cells, mask, base, panel in zip(
        raw["cells"], raw["actual"], raw["floors"], raw["counts"], strict=True
    ):
        d = independent(cells, mask, int(base))
        np.testing.assert_array_equal(panel, _array(d), strict=True)
        _closed(cells, mask, d)
    return {
        "registration": REG,
        "seal": seal,
        "panels": len(raw["counts"]),
        "verified": True,
        "summary": {
            name: {
                "masks": int(col[:, 0].sum()),
                "maxHits": col[:, 1].tolist(),
                "maxLead": col[:, 2].tolist(),
                "wins": col[:, 3].tolist(),
                "ties": col[:, 4].tolist(),
                "atLeastObserved": col[:, 5].tolist(),
                "leadAtLeastObserved": col[:, 6].tolist(),
            }
            for name, col in zip(GROUPS, raw["counts"].transpose(1, 0, 2), strict=True)
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    modes = p.add_subparsers(dest="mode", required=True)
    for name in ("capture", "grid", "physical"):
        sub = modes.add_parser(name)
        sub.add_argument("folder", type=Path)
        if name != "capture":
            sub.add_argument("seal")
        if name == "physical":
            sub.add_argument("grid_seal")
    args = p.parse_args()
    if args.mode == "capture":
        capture(args.folder)
    else:
        if args.mode == "grid":
            result = grid(args.folder, args.seal)
        else:
            from rtm_repair_memodaydory_quota_audit import physical

            result = physical(args.folder, args.seal, args.grid_seal)
        print(json.dumps(result, allow_nan=False, sort_keys=True))
