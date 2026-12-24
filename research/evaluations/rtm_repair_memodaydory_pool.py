"""Sharp finite-sample bounds for one common decision per matched report pair."""

import argparse
import json
from fractions import Fraction
from itertools import combinations_with_replacement, product
from pathlib import Path

import numpy as np
import rtm_regex_alert as io

REG = "83d0e3e71bc444ac4c94cb91cb88d4fe603d7c72"
ROOT = io.ROOT / "rtm-dory2-pool-83d0e3e71"
NAMES = ["independent", "monotone", "homogeneous"]
INFO = {"registration": REG, "columns": [*NAMES, "mean"], "endpoints": [-3, 3]}


def _validate(pairs, targets):
    if (
        type(pairs) is not tuple
        or type(targets) is not tuple
        or not 1 <= len(pairs) <= 8
        or len(pairs) != len(targets)
        or any(
            type(pair) is not tuple
            or len(pair) != 2
            or any(type(z) is not int for z in pair)
            for pair in pairs + targets
        )
        or any(t not in (0, 1) for pair in targets for t in pair)
    ):
        raise ValueError("Expect 1 to 8 integer pairs with binary decisions")


def bounds(pairs, targets):
    _validate(pairs, targets)
    fixed = 0
    flexible = []
    average = 0
    for pair, goal in zip(pairs, targets, strict=True):
        low, high = sorted(pair)
        average += goal.count(int(low + high > 0))
        if low > 0 or high <= 0:
            fixed += goal.count(int(low > 0))
        else:
            flexible.append((low, high, goal))
    independent = fixed + sum(max(g.count(1), g.count(0)) for _, _, g in flexible)
    # Positive decisions must include every point that dominates a positive one.
    above = [
        sum(1 << j for j, (u, v, _) in enumerate(flexible) if lo <= u and hi <= v)
        for lo, hi, _ in flexible
    ]
    monotone = fixed
    for mask in range(1 << len(flexible)):
        if any(mask >> i & 1 and forced & ~mask for i, forced in enumerate(above)):
            continue
        hits = sum(g.count(mask >> i & 1) for i, (_, _, g) in enumerate(flexible))
        monotone = max(monotone, fixed + hits)
    ratios = [Fraction(hi, hi - lo) for lo, hi, _ in flexible]
    homogeneous = max(
        fixed
        + sum(
            g.count(int(t > cut)) for (_, _, g), t in zip(flexible, ratios, strict=True)
        )
        for cut in {Fraction(0), *ratios}
    )
    if not average <= homogeneous <= monotone <= independent <= 2 * len(pairs):
        raise ArithmeticError("Nested pooling bounds violated")
    return independent, monotone, homogeneous, average


def _grid():
    levels = tuple(combinations_with_replacement(range(-3, 4), 2))
    for pairs in product(levels, repeat=2):
        for targets in product(tuple(product((0, 1), repeat=2)), repeat=2):
            yield pairs, targets


def capture(folder):
    data = list(_grid())
    io.save(
        folder / "pool.json",
        INFO,
        {
            "cases": np.asarray(data, dtype=np.int8),
            "counts": np.asarray([bounds(x, y) for x, y in data], dtype=np.int8),
        },
    )


def _verified(pairs, targets):
    from rtm_repair_memodaydory_poolcheck import verify

    counts = bounds(pairs, targets)
    total = sum(
        int((a > -b) == t) for (a, b), g in zip(pairs, targets, strict=True) for t in g
    )
    if verify(pairs, targets) != counts[:3] or total != counts[-1]:
        raise ArithmeticError("Matching audit or mean disagreement")
    return counts


def grid(folder, seal):
    path = folder / "pool.json"
    raw = io.load(path, seal)
    meta = json.loads(path.read_text())
    if (
        {k: v for k, v in meta.items() if k != "raw"} != INFO
        or set(raw) != {"cases", "counts"}
        or any(a.dtype != np.int8 for a in raw.values())
        or raw["counts"].shape != (12544, 4)
        or not np.array_equal(raw["cases"], list(_grid()))
    ):
        raise ValueError("Unexpected synthetic panel")
    for (x, y), saved in zip(_grid(), raw["counts"].tolist(), strict=True):
        if _verified(x, y) != tuple(saved):
            raise ValueError("Synthetic counts were changed")
    counts = raw["counts"]
    return {
        "registration": REG,
        "seal": seal,
        "verified": True,
        "cases": len(counts),
        "monotoneCosts": int((counts[:, 0] > counts[:, 1]).sum()),
        "homogeneityCosts": int((counts[:, 1] > counts[:, 2]).sum()),
        "meanBelow": dict(
            zip(NAMES, (counts[:, :3] > counts[:, 3:]).sum(0).tolist(), strict=True)
        ),
    }


def _integers(values):
    ratios = [float(x).as_integer_ratio() for x in values.ravel()]
    scale = max(d for _, d in ratios)
    nums = [n * (scale // d) for n, d in ratios]
    return tuple(zip(nums[::2], nums[1::2], strict=True))


def compare(scores, shared, truth):
    if (
        scores.shape != (20, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or shared.shape != (8, 4)
        or shared.dtype != np.bool_
        or shared.sum() != 8
        or truth.shape != (8, 4, 2)
        or truth.dtype != np.bool_
        or np.any(truth[shared][:, 0] != truth[shared][:, 1])
    ):
        raise ValueError("Need eight matching pairs and 20 finite paths")
    pred = scores > 0
    out = {}
    for base, mean in ((9, 18), (4, 19)):
        pairs = _integers(scores[base, shared])
        decisions = np.array([a + b > 0 for a, b in pairs])
        if not np.array_equal(pred[mean, ~shared], pred[base, ~shared]):
            raise ValueError("Mean path changed an unselected answer")
        if np.any(pred[mean, shared][:, 0] != pred[mean, shared][:, 1]):
            raise ValueError("Mean path did not make one common decision")
        item = {
            "meanRoundingChanges": int((decisions != pred[mean, shared][:, 0]).sum())
        }
        for name, goal in (("correct", truth), ("reproduce12", pred[12])):
            targets = tuple(map(tuple, goal[shared].astype(int).tolist()))
            counts = _verified(pairs, targets)
            unchanged = int((pred[base, ~shared] == goal[~shared]).sum())
            item[name] = {
                "outside": unchanged,
                "shared": list(counts),
                "total": [k + unchanged for k in counts],
                "measuredMean": int((pred[mean] == goal).sum()),
                "splitTargets": sum(a != b for a, b in targets),
            }
        out[str(base)] = item
    return {
        "columns": INFO["columns"],
        "rows": int(truth.size),
        "sharedRows": 16,
        "candidateHits": int((pred[12] == truth).sum()),
        "candidateSharedHits": int((pred[12, shared] == truth[shared]).sum()),
        "comparisons": out,
    }


def physical(folder, seal, grid_seal):
    check, detail = [
        json.loads((folder / f"{name}.json").read_text())
        for name in ("check", "detail")
    ]
    if (
        check.get("seal") != seal
        or check.get("reproduced") is not True
        or detail.get("seal") != seal
    ):
        raise ValueError("Need scored and independently checked measurements")
    if grid(ROOT, grid_seal) != json.loads((ROOT / "grid.json").read_text()):
        raise ValueError("Verify the synthetic panel first")
    from rtm_repair_memodaydory_equal_score import report

    if (
        json.loads(json.dumps(report("detail", folder, seal), allow_nan=False))
        != detail
    ):
        raise ValueError("Detail replay failed")
    from rtm_repair_memodaydory_equal_prepare import TEST
    from rtm_repair_memodaydory_mistake_prepare import targets

    raw = io.load(folder / "equal.json", seal)
    result = compare(raw["scores"], raw["shared"], targets(TEST)[0])
    if (
        result["candidateHits"] != check["hits"][12]
        or result["candidateSharedHits"] != check["quantities"]["hits"][12][0]
        or any(
            result["comparisons"][str(j)]["correct"]["measuredMean"] != check["hits"][i]
            for j, i in ((9, 18), (4, 19))
        )
    ):
        raise ArithmeticError("Inconsistent measured counts")
    return {
        "registration": REG,
        "seal": seal,
        "gridSeal": grid_seal,
        "verified": True,
        **result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("capture", "grid", "physical"):
        p = sub.add_parser(name)
        p.add_argument("folder", type=Path)
        if name != "capture":
            p.add_argument("seal")
        if name == "physical":
            p.add_argument("grid_seal")
    args = parser.parse_args()
    if args.cmd == "capture":
        capture(args.folder)
    else:
        data = (
            grid(args.folder, args.seal)
            if args.cmd == "grid"
            else physical(args.folder, args.seal, args.grid_seal)
        )
        print(json.dumps(data, sort_keys=True, allow_nan=False))
