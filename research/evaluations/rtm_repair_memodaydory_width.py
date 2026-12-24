"""Paired changes in maxima of four adjacent report pairs, with exact moments."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import comb
from pathlib import Path

import numpy as np
import rtm_regex_alert as io

REG = "d7fb4f67f68d2bab11cc2a8a38f049fc32fb249c"
ROOT = io.ROOT / "rtm-dory2-width-d7fb4f67f"
INFO = {
    "registration": REG,
    "powers": [1, 2],
    "columns": ["meanNum", "meanDen", "varNum", "varDen"],
}
BASE = (5, 6, 7, 8) * 2


def _max(v, group):
    return max(v[i] for i in group)


def _change(x, y, g, p):
    return _max(y, g) ** p - _max(x, g) ** p


def moments(x, y, p):
    n = len(x)
    if (
        n not in (8, 32)
        or len(y) != n
        or type(p) is not int
        or p not in (1, 2)
        or any(type(z) is not int or z <= 0 for v in (x, y) for z in v)
    ):
        raise ValueError(
            "Require 8 or 32 pairs of positive integer lengths and power 1 or 2"
        )
    b = n // 4
    count = comb(n, 4)
    sums = defaultdict(int)
    square = 0
    for group in combinations(range(n), 4):
        diff = _change(x, y, group, p)
        if diff:
            square += diff**2
            for k in range(5):
                for subset in combinations(group, k):
                    sums[subset] += diff
    # The coefficient for (S,U) is (1-1)^|S intersect U|.
    disjoint = sum((-1) ** len(subset) * total**2 for subset, total in sums.items())
    mean = Fraction(b * sums[()], count)
    second = Fraction(b * square, count) + Fraction(
        b * (b - 1) * disjoint, count * comb(n - 4, 4)
    )
    if second < mean**2:
        raise ArithmeticError("Negative grouped variance")
    return mean, second - mean**2


def _encode(values):
    return [k for v in values for k in (v.numerator, v.denominator)]


def _cases():
    return [
        BASE[:4] + tuple(a + b for a, b in zip(BASE[4:], step, strict=True))
        for step in product(range(-2, 3), repeat=4)
    ]


def capture(folder):
    cases = _cases()
    io.save(
        folder / "width.json",
        INFO,
        {
            "before": np.asarray(BASE, np.int64),
            "after": np.asarray(cases, np.int64),
            "moments": np.asarray(
                [[_encode(moments(BASE, y, p)) for p in (1, 2)] for y in cases],
                np.int64,
            ),
        },
    )


def _verified(x, y, p):
    from rtm_repair_memodaydory_widthcheck import verify

    result = moments(x, y, p)
    if result != verify(x, y, p):
        raise ArithmeticError("Mismatched paired moments")
    return result


def _partitions(x, y, p):
    if len(x) != 8 or len(y) != 8:
        raise ValueError("Only exhaust eight pairs")
    diffs = []
    for rest in combinations(range(1, 8), 3):
        first = (0, *rest)
        second = tuple(i for i in range(8) if i not in first)
        diffs.append(_change(x, y, first, p) + _change(x, y, second, p))
    mean = Fraction(sum(diffs), 35)
    return diffs, (mean, sum((a - mean) ** 2 for a in diffs) / 35)


def grid(folder, digest):
    path = folder / "width.json"
    raw = io.load(path, digest)
    meta = json.loads(path.read_text())
    cases = _cases()
    if (
        {k: v for k, v in meta.items() if k != "raw"} != INFO
        or set(raw) != {"before", "after", "moments"}
        or any(v.dtype != np.int64 for v in raw.values())
        or not np.array_equal(raw["before"], BASE)
        or not np.array_equal(raw["after"], cases)
        or raw["moments"].shape != (625, 2, 4)
    ):
        raise ValueError("Unexpected width grid")
    report = []
    for p in (1, 2):
        smaller = any_rise = mean_rise = total_rises = 0
        example = None
        for i, y in enumerate(cases):
            value = _verified(BASE, y, p)
            diffs, brute = _partitions(BASE, y, p)
            if value != brute or _encode(value) != raw["moments"][i, p - 1].tolist():
                raise ArithmeticError("Width moments failed enumeration")
            if sum(y) < sum(BASE):
                smaller += 1
                total_rises += sum(a > 0 for a in diffs)
                any_rise += int(max(diffs) > 0)
                mean_rise += int(value[0] > 0)
                if example is None and value[0] > 0 and min(diffs) < 0:
                    example = {
                        "after": list(y),
                        "range": [min(diffs), max(diffs)],
                        "mean": str(value[0]),
                        "var": str(value[1]),
                    }
        report.append(
            {
                "power": p,
                "shorter": smaller,
                "anyRise": any_rise,
                "meanRise": mean_rise,
                "positivePartitions": total_rises,
                "example": example,
            }
        )
    return {
        "registration": REG,
        "verified": True,
        "seal": digest,
        "cases": len(cases),
        "partitionsEach": 35,
        "panels": report,
    }


def panel(lengths):
    if lengths.shape != (2, 8, 8) or lengths.dtype != np.int64 or np.any(lengths <= 0):
        raise ValueError("Expected 64 positive lengths for each path")
    pairs = lengths.reshape(2, 32, 2).max(-1)
    x, y = map(tuple, pairs.tolist())
    blocks = lengths.max(-1).tolist()
    report = []
    for p in (1, 2):
        mean, var = _verified(x, y, p)
        before, after = (sum(t**p for t in v) for v in blocks)
        observed = after - before
        if not var and observed != mean:
            raise ArithmeticError("Constant change not recovered")
        report.append(
            {
                "power": p,
                "before": before,
                "after": after,
                "observed": observed,
                "mean": str(mean),
                "variance": str(var),
            }
        )
    return {
        "tokens": [sum(v) for v in lengths.reshape(2, -1).tolist()],
        "widths": blocks,
        "panels": report,
    }


def physical(folder, digest, grid_digest):
    cube = json.loads((folder / "cube.json").read_text())
    if cube.get("seal") != digest or cube.get("verified") is not True:
        raise ValueError("Require primary and factorial verification")
    if grid(ROOT, grid_digest) != json.loads((ROOT / "grid.json").read_text()):
        raise ValueError("Synthetic verification missing")
    from rtm_repair_memodaydory_cube import physical as factorial

    if (
        factorial(
            folder,
            digest,
            "a3265cd1b8d1f187993e3a5f04be32c4a9ae154774ea9b98c12cae56742bfa66",
        )
        != cube
    ):
        raise ValueError("Factorial audit mismatch")
    raw = io.load(folder / "unit.json", digest)
    return {
        "registration": REG,
        "seal": digest,
        "gridSeal": grid_digest,
        "verified": True,
        **{k: panel(raw[k]) for k in ("lengths", "isolatedLengths")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="cmd", required=True)
    for command in ("capture", "grid", "physical"):
        sub = commands.add_parser(command)
        sub.add_argument("folder", type=Path)
        if command != "capture":
            sub.add_argument("digest")
        if command == "physical":
            sub.add_argument("grid_digest")
    args = parser.parse_args()
    if args.cmd == "capture":
        capture(args.folder)
    else:
        data = (
            grid(args.folder, args.digest)
            if args.cmd == "grid"
            else physical(args.folder, args.digest, args.grid_digest)
        )
        print(json.dumps(data, sort_keys=True, allow_nan=False))
