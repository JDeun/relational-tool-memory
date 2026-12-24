"""Seal a synthetic grid and interpret timing after the primary and parity replays."""

import argparse
import json
from itertools import permutations, product
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_skew import bounds, describe, signs
from rtm_repair_memodaydory_skewcheck import vertices

REG = "37d6c158fb0e749567071bf66377c25214076a63"
META = {
    "registration": REG,
    "cases": 26244,
    "times": [1, 2, 3],
    "weights": [1, 2, 3],
    "slots": 3,
    "batches": 2,
    "columns": ["constant", "shared", "separate"],
}


def cases():
    for (u0, v0), (u1, v1) in product(permutations(range(3), 2), repeat=2):
        for a, b, left, right in product(
            product((1, 2, 3), repeat=2),
            product((1, 2, 3), repeat=2),
            (1, 2, 3),
            (1, 2, 3),
        ):
            yield a, b, (u0, u1), (v0, v1), 3, left, right


def capture(folder):
    rows = []
    for args in cases():
        r = bounds(*args)
        c, w = r["shared"][1]
        rows.append((c, w, r["separate"][1][1]))
    io.save(folder / "linear.json", META, {"forms": np.array(rows, dtype=np.int64)})


def grid(folder, seal):
    path = folder / "linear.json"
    saved = io.load(path, seal)
    meta = json.loads(path.read_text())
    if (
        set(saved) != {"forms"}
        or saved["forms"].shape != (META["cases"], 3)
        or saved["forms"].dtype != np.int64
        or {k: v for k, v in meta.items() if k != "raw"} != META
    ):
        raise ValueError("Unexpected timing grid")
    identical = tied = flat = changes = 0
    for args, (c, w, h) in zip(cases(), saved["forms"].tolist(), strict=True):
        observed = {"shared": [(c, -w), (c, w)], "separate": [(c, -h), (c, h)]}
        if observed != vertices(*args) or observed != bounds(*args) or not 0 <= w <= h:
            raise ArithmeticError("Synthetic response mismatch")
        identical += w == h
        tied += c == 0
        flat += w == 0 and h > 0
        changes += abs(c) >= w and abs(c) < h
    return {
        "registration": REG,
        "seal": seal,
        "cases": META["cases"],
        "sameWidth": identical,
        "startTied": tied,
        "flatOnlyWhenShared": flat,
        "canCrossOnlyWhenSeparate": changes,
        "verified": True,
    }


def sensitivity(ns, order, peak, hits, direct, candidate=8):
    arms = 20
    if any(
        a.dtype != np.int64 or a.shape != (arms, 8) or (a <= 0).any()
        for a in (ns, peak)
    ):
        raise ValueError("Need 20 x 8 positive times and peaks")
    if (
        order.shape != (8, arms)
        or order.dtype != np.int64
        or not (np.sort(order, axis=1) == np.arange(arms)).all()
    ):
        raise ValueError("Incomplete order")
    if (
        len(hits) != arms
        or any(type(h) is not int or not 0 <= h <= 64 for h in hits)
        or candidate != 8
        or not direct
        or len(set(direct)) != len(direct)
        or any(
            type(j) is not int or not 1 <= j < arms or j in (6, 8, 16) for j in direct
        )
    ):
        raise ValueError("Invalid endpoints")
    # The archived order maps slot to path. Invert it once for all comparisons.
    positions = np.argsort(order, axis=1).T.tolist()
    ns = ns.tolist()
    peers = sorted(direct, key=lambda j: (-hits[j], sum(ns[j]), j))
    best = peers[0]
    leaders = [j for j in peers if hits[j] == hits[best]]
    comparisons = {}
    i = candidate
    for j in [0, 6, 16, *leaders]:
        args = (
            tuple(ns[i]),
            tuple(ns[j]),
            tuple(positions[i]),
            tuple(positions[j]),
            arms,
        )
        entry = {
            "total": describe(*args, 1, 1),
            "perCorrect": None,
            "limit105": None,
            "rss105": 20 * int(peak[i].max()) <= 21 * int(peak[j].max()),
            "passesMeasured": False,
        }
        if hits[i] * hits[j]:
            entry["perCorrect"] = describe(*args, hits[j], hits[i])
            entry["limit105"] = describe(*args, 20 * hits[j], 21 * hits[i])
            c = entry["limit105"]["shared"]["intercept"]
            entry["passesMeasured"] = entry["rss105"] and signs(c, 0, 0, 1)[0] <= 0
        comparisons[str(j)] = entry
    return {
        "candidate": i,
        "bestDirect": best,
        "directLeaders": leaders,
        "comparisons": comparisons,
    }


def physical(folder, seal):
    parity = json.loads((folder / "parity.json").read_text())
    if parity.get("seal") != seal or parity.get("verified") is not True:
        raise ValueError("Complete the parity audit first")
    from rtm_repair_memodaydory_parityaudit import physical as replay

    if replay(folder, seal) != parity:
        raise ValueError("Parity replay mismatch")
    from rtm_repair_memodaydory_agree_score import DIRECT

    primary = json.loads((folder / "scores.json").read_text())
    raw = io.load(folder / "agree.json", seal)
    result = sensitivity(raw["ns"], raw["order"], raw["peak"], primary["hits"], DIRECT)
    best = result["bestDirect"]
    if (
        best != primary["bestDirect"]
        or result["comparisons"][str(best)]["passesMeasured"] != primary["cost"]
    ):
        raise ArithmeticError("Timing gate disagrees with main measurement")
    return {"registration": REG, "seal": seal, "verified": True, **result}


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
