"""Synthetic subset grid and a post-verification decomposition of the signed intervention."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_parity import decisions, decompose
from rtm_repair_memodaydory_paritycheck import audit

REG = "0f230a89a1da2df2ee6691e378c5aecb3c2d9806"
ARMS = (6, 8, 11, 16)
PARTS = ("oddResidualMean", "oddResidualDifference", "evenMean", "evenDifference")
GRID = {
    "registration": REG,
    "parts": list(PARTS),
    "values": [-1, 0, 1],
    "axes": ["x", "p", "n", "d"],
    "pairs": 3**8,
}


def _grid():
    return product(product(GRID["values"], repeat=2), repeat=4)


def capture(folder):
    data = np.array([decisions(*case) for case in _grid()], dtype=np.bool_)
    io.save(folder / "subsets.json", GRID, {"predictions": data})


def _paired(args, y):
    value = decompose(*args, y)
    if value != audit(*args, y):
        raise ArithmeticError("Independent permutation replay failed")
    return value


def grid(folder, digest):
    path = folder / "subsets.json"
    arrays = io.load(path, digest)
    meta = json.loads(path.read_text())
    if {k: v for k, v in meta.items() if k != "raw"} != GRID or set(arrays) != {
        "predictions"
    }:
        raise ValueError("Unexpected subset archive")
    saved = arrays["predictions"]
    if saved.shape != (3**8, 16, 2) or saved.dtype != np.bool_:
        raise ValueError("Bad subset decisions")
    count = cancel = unchanged = 0
    for args, frozen in zip(_grid(), saved.tolist(), strict=True):
        if decisions(*args) != frozen:
            raise ValueError("Subset decision mismatch")
        for y in product((False, True), repeat=2):
            result = _paired(args, y)
            if result["masks"] != frozen:
                raise ArithmeticError("Decisions changed after label join")
            count += 1
            for i in range(2):
                if frozen[0][i] == frozen[15][i]:
                    unchanged += 1
                    if any(row[i] for row in result["fixed"]):
                        cancel += 1
    return {
        "seal": digest,
        "registration": REG,
        "cases": count,
        "constantEndpointRows": unchanged,
        "constantRowsWithCancellation": cancel,
        "permutationsPerCase": 24,
        "verified": True,
    }


def _summary(records):
    n = len(records)
    endpoints = [
        (r["masks"][0][j] == y[j], r["masks"][-1][j] == y[j])
        for r, y in records
        for j in range(2)
    ]
    fixed = sum(not old and new for old, new in endpoints)
    lost = sum(old and not new for old, new in endpoints)
    totals = {
        key: [sum(sum(r[key][i]) for r, _ in records) for i in range(4)]
        for key in ("fixed", "lost")
    }
    net = [a - b for a, b in zip(totals["fixed"], totals["lost"], strict=True)]
    if sum(net) != 24 * (fixed - lost):
        raise ArithmeticError("Paired change mismatch")
    return {
        "pairs": n,
        "fixedFrom16": fixed,
        "lostFrom16": lost,
        "hits16": sum(old for old, _ in endpoints),
        "hits8": sum(new for _, new in endpoints),
        "fixedNumerators": totals["fixed"],
        "lostNumerators": totals["lost"],
        "netNumerators": net,
    }


def paired(scores, yes, conflict):
    if (
        scores.shape != (20, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or yes.shape != (8, 4, 2)
        or yes.dtype != np.bool_
        or conflict.shape != (8, 4)
        or conflict.dtype != np.bool_
        or not np.array_equal(conflict, yes[..., 0] != yes[..., 1])
    ):
        raise ValueError("Expected complete Dory margins and paired answers")
    buckets = {"all": [], "conflict": [], "invariant": []}
    for b, i in np.ndindex(8, 4):
        args = tuple(tuple(scores[a, b, i].tolist()) for a in ARMS)
        truth = tuple(yes[b, i].tolist())
        pair = (_paired(args, truth), truth)
        buckets["all"].append(pair)
        buckets["conflict" if conflict[b, i] else "invariant"].append(pair)
    return {k: _summary(v) for k, v in buckets.items()}


def physical(folder, digest):
    # Only verified captures from the registered measurement may be interpreted.
    primary, checked, detail = [
        json.loads((folder / name).read_text())
        for name in ("scores.json", "check.json", "detail.json")
    ]
    if (
        checked.get("seal") != digest
        or detail.get("seal") != digest
        or checked.get("reproduced") is not True
        or any(checked.get(k) != v for k, v in primary.items())
    ):
        raise ValueError("Require the primary score, verification and detail first")
    from rtm_repair_memodaydory_agree_score import report

    if (
        json.loads(json.dumps(report("detail", folder, digest), allow_nan=False))
        != detail
    ):
        raise ValueError("Detail replay changed")
    from rtm_repair_memodaydory_agree_prepare import TEST
    from rtm_repair_memodaydory_mistake_prepare import targets

    yes, conflict, _ = targets(TEST)
    s = io.load(folder / "agree.json", digest)["scores"]
    result = paired(s, yes, conflict)
    for j, key in enumerate(("conflict", "invariant")):
        for arm in (8, 16):
            if (
                result[key][f"hits{arm}"] != primary["byType"][arm][j]
                or result["all"][f"hits{arm}"] != primary["hits"][arm]
            ):
                raise ArithmeticError("Measured endpoints disagree with primary report")
    return {
        "registration": REG,
        "seal": digest,
        "arms": list(ARMS),
        "components": list(PARTS),
        "denominator": 24,
        "observed": result,
        "verified": True,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["capture", "grid", "physical"])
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
