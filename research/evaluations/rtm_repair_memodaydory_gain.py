"""Exact answer envelopes for bounded source-score amplification.

No new predictions or model evaluation. Physical panels may only be audited
after their original scorecard, independent check and replay are verified.
"""

import argparse
import json
from fractions import Fraction
from itertools import pairwise, product
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_gaincheck import check

REG = "becf60f96199b7388a0f2decb4770d7e1b99ec9f"
ARMS = (0, 2, 1)
WRITES = (8, 10, 12)


def _patterns(scores):
    """One representative of every open interval and every boundary."""
    if (
        scores.ndim != 2
        or scores.shape[1] != 2
        or not 1 <= len(scores) <= 32
        or scores.dtype != np.float32
        or np.ma.isMaskedArray(scores)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected 1..32 pairs of finite FP32 scores")
    lines = []
    points = {Fraction(0), Fraction(1)}
    for pair in scores.tolist():
        x, y = map(Fraction, pair)
        slope = (x - y) / 2
        lines.append((x, y, slope))
        if slope:
            for z in (-x / slope, y / slope):
                if 0 < z < 1:
                    points.add(z)
    edges = sorted(points)
    grid = sorted(points | {(l + r) / 2 for l, r in pairwise(edges)})
    predicted = np.array(
        [[(x + g * s > 0, y - g * s > 0) for g in grid] for x, y, s in lines],
        dtype=bool,
    )
    return [abs(x - y) for x, y, _ in lines], predicted


def bounds(scores, yes):
    if (
        not isinstance(scores, np.ndarray)
        or not isinstance(yes, np.ndarray)
        or yes.shape != scores.shape
        or yes.dtype != np.bool_
        or np.ma.isMaskedArray(yes)
    ):
        raise ValueError("Expected aligned binary targets")
    gaps, patterns = _patterns(scores)
    correct = (patterns == yes[:, None, :]).sum(2)
    # Group equal gaps before taking prefix maxima: the group has one g.
    levels = {}
    for gap, row in zip(gaps, correct, strict=True):
        levels[gap] = levels.get(gap, 0) + row
    best = np.zeros(correct.shape[1], dtype=np.int64)
    for gap in sorted(levels):
        best = levels[gap] + np.maximum.accumulate(best)
    out = {
        "zero": int(correct[:, 0].sum()),
        "constant": int(correct.sum(0).max()),
        "monotone": int(best.max()),
        "free": int(correct.max(1).sum()),
    }
    if list(out.values()) != sorted(out.values()) or out != check(scores, yes):
        raise ArithmeticError("Exact paired bounds disagree")
    return out


def grid():
    """Exhaust all labels instead of sampling or assigning a hidden target."""
    values = (-5, -3, -1, 0, 1, 3, 5)
    names = ("zero", "constant", "monotone", "free")
    hist = {name: [0] * 5 for name in names}
    counts = dict.fromkeys(names[1:], 0)
    n = 0
    for numbers in product(values, repeat=4):
        scores = np.array(numbers, np.float32).reshape(2, 2)
        for labels in product((False, True), repeat=4):
            yes = np.array(labels).reshape(2, 2)
            out = bounds(scores, yes)
            for name, k in out.items():
                hist[name][k] += 1
            for prev, name in pairwise(names):
                counts[name] += int(out[name] > out[prev])
            n += 1
    if n != 38416 or any(sum(row) != n for row in hist.values()):
        raise ArithmeticError("Incomplete grid")
    return {
        "registration": REG,
        "synthetic": True,
        "verified": True,
        "combinations": n,
        "values": list(values),
        "histograms": hist,
        "improvedOverPrevious": counts,
    }


def audit(scores, yes):
    if (
        scores.shape != (16, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or yes.shape != (8, 4, 2)
        or yes.dtype != np.bool_
    ):
        raise ValueError("Need the complete 16-path contrast panel")
    correct = (scores > 0) == yes
    result = []
    for i, j in zip(ARMS, (13, 14, 15), strict=True):
        src = scores[i].reshape(32, 2)
        base = correct[i].reshape(32, 2)
        optimum = bounds(src, yes.reshape(32, 2))
        if optimum["zero"] != base.sum():
            raise ArithmeticError("Original hits changed")
        _, patterns = _patterns(src)
        outside = {}
        for arm in (*WRITES, j):
            attempted = (scores[arm] > 0).reshape(32, 2)
            missing = ~np.any((patterns == attempted[:, None, :]).all(2), 1)
            hits = correct[arm].reshape(32, 2)
            outside[str(arm)] = {
                "pairs": int(missing.sum()),
                "fixed": int((hits & ~base)[missing].sum()),
                "lost": int((base & ~hits)[missing].sum()),
            }
        result.append(
            {
                "from": i,
                "direct": j,
                "observed": int(correct[j].sum()),
                "bounds": optimum,
                "outside": outside,
            }
        )
    return result


def report(folder, seal):
    # Never reconstruct assignments before checking both primary receipts.
    detail = json.loads((folder / "detail.json").read_text())
    verified = json.loads((folder / "check.json").read_text())
    if (
        detail.get("seal") != seal
        or verified.get("seal") != seal
        or not verified.get("reproduced")
        or not detail.get("crossing", {}).get("restored")
    ):
        raise ValueError("Primary verification and restoration required")
    from rtm_repair_memodaydory_contrast_score import report as primary

    if (
        json.loads(json.dumps(primary("detail", folder, seal), allow_nan=False))
        != detail
    ):
        raise ValueError("Inconsistent primary replay")
    from rtm_repair_memodaydory_contrast_prepare import TEST
    from rtm_repair_memodaydory_mistake_prepare import targets

    raw = io.load(folder / "contrast.json", seal)
    return {
        "registration": REG,
        "seal": seal,
        "verified": True,
        "diagnostic": audit(raw["scores"], targets(TEST)[0]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("grid")
    p = sub.add_parser("audit")
    p.add_argument("folder", type=Path)
    p.add_argument("digest")
    args = parser.parse_args()
    result = grid() if args.mode == "grid" else report(args.folder, args.digest)
    print(json.dumps(result, allow_nan=False, sort_keys=True))
