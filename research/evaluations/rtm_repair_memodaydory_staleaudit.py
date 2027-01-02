"""Stale source replay on a complete synthetic grid or a verified isolation run."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_stale import summarize

REG = "1554339938319a22d18c4467b51c0104d7c46553"
META = {
    "registration": REG,
    "situations": 2,
    "questions": 2,
    "sides": 2,
    "readers": 2,
    "patterns": 2**16,
    "fixedTimes": [21, 20],
    "bitOrder": "big",
}


def capture(folder):
    values = np.arange(2**16, dtype=">u2").view(np.uint8)
    bits = np.unpackbits(values, bitorder="big").reshape(-1, 2, 2, 2, 2).astype(bool)
    io.save(folder / "stale.json", META, {"predictions": bits})


def grid(folder, seal):
    path = folder / "stale.json"
    raw = io.load(path, seal)
    info = json.loads(path.read_text())
    if {k: v for k, v in info.items() if k != "raw"} != META or set(raw) != {
        "predictions"
    }:
        raise ValueError("Unexpected grid metadata")
    values = raw["predictions"]
    if values.shape != (65536, 2, 2, 2, 2) or values.dtype != np.bool_:
        raise ValueError("Wrong grid shape or type")
    idx = (
        np.packbits(values.reshape(65536, 16), axis=1, bitorder="big")
        .view(">u2")
        .ravel()
    )
    if not np.array_equal(idx, np.arange(65536)):
        raise ValueError("Missing or reordered grid patterns")
    truth = np.tile([[True, False], [False, False]], (2, 1, 1))
    opposite = unequal = joint = 0
    for a, b in values:
        middle = summarize(a, b, truth, *META["fixedTimes"])[1]
        lo, hi = middle["gap"]
        unequal += lo != hi
        opposite += lo < 0 < hi
        joint += middle["joint"] == 1
    return {
        "registration": REG,
        "seal": seal,
        "verified": True,
        "cases": len(values),
        "oneSwapDifferentGap": unequal,
        "oneSwapOppositeRank": opposite,
        "oneSwapDifferentJoint": joint,
    }


def panel(raw, truth, layout, primary, reversed_hits):
    scores = raw["scores"]
    ns = raw["ns"]
    if (
        scores.shape != (24, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or ns.shape != (24, 8)
        or ns.dtype != np.int64
        or (ns <= 0).any()
        or truth.shape != (8, 4, 2)
        or truth.dtype != np.bool_
        or layout.shape != (8, 4)
        or layout.dtype.kind not in "ui"
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
    ):
        raise ValueError("Invalid paired timing or layout")
    # Undo batching, then retain all four question-language pairs in one scenario.
    order = layout.ravel().argsort()
    y = truth.reshape(32, 2)[order].reshape(8, 4, 2)
    preds = (scores.reshape(24, 32, 2)[:, order] > 0).reshape(24, 8, 4, 2)
    if (
        not np.array_equal(y[:, 0::2], y[:, 1::2])
        or not ((y[:, :, 0] != y[:, :, 1]).sum(1) == 2).all()
        or (preds == y).sum((1, 2, 3)).tolist() != primary["hits"]
        or (preds[..., ::-1] == y).sum((1, 2, 3)).tolist() != reversed_hits
    ):
        raise ValueError("Inconsistent panel or verified endpoints")
    comparisons = [
        (8, j) for j in dict.fromkeys([10, 14, 15, 16, 22, primary["bestDirect"]])
    ]
    comparisons.extend([(14, 0), (22, 18)])
    totals = list(map(sum, ns.tolist()))
    rows = []
    for i, j in comparisons:
        result = summarize(preds[i], preds[j], y, totals[i], totals[j])
        if sum(r["masks"] for r in result) != 256:
            raise ArithmeticError("Unaccounted common source errors")
        rows.append({"paths": [i, j], "byCount": result})
    return rows


def physical(folder, seal):
    primary, check, detail = [
        json.loads((folder / key).read_text())
        for key in ("scores.json", "check.json", "detail.json")
    ]
    if (
        check.get("seal") != seal
        or detail.get("seal") != seal
        or check.get("reproduced") is not True
        or any(check.get(k) != v for k, v in primary.items())
    ):
        raise ValueError("Need completed primary checks")
    from rtm_repair_memodaydory_isolate_score import report

    if (
        json.loads(json.dumps(report("detail", folder, seal), allow_nan=False))
        != detail
    ):
        raise ValueError("Detail mismatch")
    from rtm_repair_memodaydory_isolate_prepare import TEST
    from rtm_repair_memodaydory_mistake_prepare import design, targets

    data = io.load(folder / "isolate.json", seal)
    results = panel(
        data,
        targets(TEST)[0],
        design(TEST)[1],
        primary,
        detail["crossing"]["reversedHits"],
    )
    return {"registration": REG, "seal": seal, "verified": True, "comparisons": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("capture", "grid", "physical"))
    cli.add_argument("folder", type=Path)
    cli.add_argument("digest", nargs="?")
    args = cli.parse_args()
    if args.action == "capture" and args.digest is None:
        capture(args.folder)
    elif args.action in ("grid", "physical") and args.digest:
        run = grid if args.action == "grid" else physical
        print(
            json.dumps(run(args.folder, args.digest), allow_nan=False, sort_keys=True)
        )
    else:
        cli.error("Use capture <folder> or grid/physical <folder> <digest>")
