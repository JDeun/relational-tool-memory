"""Reweight paired Dory batches only after prediction and independent checks."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_load import FIELDS, evaluate, limits

REG = "7e197b60b0adb59fd7d26715d78ad11c738a856e"
ROOT = io.ROOT / "rtm-dory2-load-7e197b60b"
AXIS = "264b015353774f16997bac2c6e021ed1e03b8b8f35714d38f994995f856c40ae"
BP = (0, 2500, 10000)
META = {
    "registration": REG,
    "basisPoints": list(BP),
    "fields": list(FIELDS),
    "peaks": [[21, 20], [22, 20]],
    "times": [20, 21, 40, 42],
    "hits": [1, 2, 3, 4],
}


def examples():
    levels = tuple(product(META["times"], META["hits"]))
    for (t, h), (u, k), (v, j), (w, l) in product(levels, repeat=4):
        yield ((t, h, 21, u, k, 20), (v, j, 22, w, l, 20))


def capture(folder):
    pred = np.asarray([[evaluate(row, bp)[0] for bp in BP] for row in examples()], bool)
    io.save(folder / "load.json", META, {"predictions": pred})


def grid(folder, digest):
    from rtm_repair_memodaydory_loadcheck import verify

    path = folder / "load.json"
    raw = io.load(path, digest)
    info = json.loads(path.read_text())
    if (
        set(raw) != {"predictions"}
        or {k: v for k, v in info.items() if k != "raw"} != META
    ):
        raise ValueError("Wrong load archive")
    pred = raw["predictions"]
    if pred.shape != (65536, 3, 4) or pred.dtype != np.bool_:
        raise ValueError("Incomplete load grid")
    both_pass = missed = missed_strict = 0
    for rows, expected in zip(examples(), pred.tolist(), strict=True):
        for bp, saved in zip(BP, expected, strict=True):
            if tuple(saved) != verify(rows, bp):
                raise ArithmeticError("Independent cost check failed")
        if all(20 * t * k <= 21 * u * h for t, h, _, u, k, _ in rows):
            both_pass += 1
            if not expected[-1][2]:
                missed += 1
                missed_strict += int(expected[-1][1])
    if (pred[:, 1:] & ~pred[:, :-1]).any():
        raise ArithmeticError("Non-nested uncertainty sets")
    return {
        "registration": REG,
        "seal": digest,
        "verified": True,
        "cases": len(pred),
        "successes": pred.sum(0).tolist(),
        "bothEndpointsPass": both_pass,
        "hiddenFailure": missed,
        "hiddenFailureDespiteStrictAccuracy": missed_strict,
    }


def compare(raw, correct, best):
    if type(best) is not int or best not in (
        1,
        2,
        3,
        5,
        13,
        14,
        17,
        18,
        19,
        20,
        21,
        22,
        27,
        28,
        29,
    ):
        raise ValueError("Invalid fixed direct reference")
    if correct.dtype != np.bool_ or correct.shape != (30, 8, 4, 2):
        raise ValueError("Expected eight batches of paired answers per path")
    ns, peak = raw["ns"], raw["peak"]
    for x in (ns, peak):
        if x.dtype != np.int64 or x.shape != (30, 8) or (x <= 0).any():
            raise ValueError("Invalid batch resources")
    hits = correct.sum((2, 3))

    def inputs(j):
        return list(
            zip(ns[j].tolist(), hits[j].tolist(), peak[j].tolist(), strict=True)
        )

    results = []
    for a, b in [(24, j) for j in dict.fromkeys((best, 0, 8, 12, 25))] + [
        (12, 27),
        (8, 20),
        (14, 0),
    ]:
        rows = [u + v for u, v in zip(inputs(a), inputs(b), strict=True)]
        results.append({"paths": [a, b], "batches": rows, **limits(rows)})
    return results


def physical(folder, digest, grid_digest):
    from rtm_repair_memodaydory_axisaudit import physical as axis

    if json.loads((folder / "axis.json").read_text()) != axis(folder, digest, AXIS):
        raise ValueError("Complete and verify the final sign audit first")
    if json.loads((ROOT / "grid.json").read_text()) != grid(ROOT, grid_digest):
        raise ValueError("Missing independent synthetic check")
    from rtm_repair_memodaydory_holdback_prepare import TEST
    from rtm_repair_memodaydory_mistake_prepare import targets

    primary = json.loads((folder / "scores.json").read_text())
    raw = io.load(folder / "holdback.json", digest)
    correct = (raw["scores"] > 0) == targets(TEST)[0]
    if correct.sum((1, 2, 3)).tolist() != primary["hits"]:
        raise ValueError("Changed hit count")
    rows = compare(raw, correct, primary["bestDirect"])
    ref = rows[0]["uniform"]
    if (ref[2] and ref[3]) != primary["cost"]:
        raise ArithmeticError("Primary cost mismatch")
    return {
        "registration": REG,
        "seal": digest,
        "gridSeal": grid_digest,
        "fields": list(FIELDS),
        "verified": True,
        "comparisons": rows,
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
