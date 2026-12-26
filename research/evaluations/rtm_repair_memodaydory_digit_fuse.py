"""Post-seal bounds for shared final-score rules in the 33-path experiment."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_fuseaudit import KEYS, REG, bitmask, certificate, limits
from rtm_repair_memodaydory_fusegrid import families
from rtm_repair_memodaydory_fusegrid_check import verify, witness


def _one(rows, goals, active, source, destination, mean_arm):
    original = rows[source]
    measured = rows[destination]
    indices = np.flatnonzero(active)
    n = len(indices)
    x = original[active]
    table = families(x)
    if not verify(x, table):
        raise ArithmeticError("Independent interval audit failed")
    if mean_arm is None:
        if original[~active].tobytes() != measured[~active].tobytes():
            raise ValueError("Unchanged observations differ")
    else:
        pooled = np.where(active[:, None], original.mean(1, keepdims=True), original)
        if pooled.tobytes() != rows[mean_arm].tobytes():
            raise ValueError("Measured scalar control differs")
    base = bitmask(x > 0)
    average = bitmask(np.repeat(x.astype(float).sum(1) > 0, 2))
    if mean_arm is not None and average != bitmask(rows[mean_arm, active] > 0):
        raise ValueError("Rounded pooling sign differs from real arithmetic")
    if base not in table["plain"] or average not in table["mean"]:
        raise ArithmeticError("Endpoint missing")
    methods = {"unchanged": (base,), "average": (average,), **table}
    result = {
        "source": source,
        "destination": destination,
        "fixedMean": mean_arm,
        "activePairIndices": indices.tolist(),
        "countMasks": {k: len(v) for k, v in table.items()},
    }
    for key, targets in (("candidate", measured > 0), ("truth", goals)):
        target = bitmask(targets[active])
        fixed = (original[~active] > 0) != targets[~active]
        fixed_errors = int(fixed.sum())
        fixed_pair_errors = int(fixed.any(-1).sum())
        bad = certificate(table["joint"], target, n)
        if bad != witness(x, target):
            raise ArithmeticError("Invalid sign certificate")
        result[key] = part = {
            "offErrors": fixed_errors,
            "offPairErrors": fixed_pair_errors,
            "jointWitness": [[int(indices[k // 2]), int(k % 2)] for k in bad],
        }
        for name, masks in methods.items():
            hits, both = limits(masks, target, n)
            part[name] = {
                "matches": hits,
                "pairsMatched": both,
                "minErrorsFull": fixed_errors + 2 * n - hits,
                "minPairErrorsFull": fixed_pair_errors + n - both,
            }
        same = targets[active, 0] == targets[active, 1]
        if same.all() and (
            part["mean"]["pairsMatched"] != part["joint"]["pairsMatched"]
            or part["average"]["pairsMatched"] < part["unchanged"]["pairsMatched"]
        ):
            raise ArithmeticError("Common-target theorem violated")
        if not same.any() and (
            part["plain"]["pairsMatched"] != part["joint"]["pairsMatched"]
            or part["average"]["pairsMatched"]
        ):
            raise ArithmeticError("Opposite-target theorem violated")
    counted = (measured > 0) == goals
    result["measured"] = {
        "hits": int(counted[active].sum()),
        "both": int(counted[active].all(-1).sum()),
        "hitsFull": int(counted.sum()),
        "bothFull": int(counted.all(-1).sum()),
    }
    return result


def compare(scores, yes, shared, near, boundary):
    if (
        type(scores) is not np.ndarray
        or scores.dtype != np.float32
        or scores.shape != (33, 8, 4, 2)
        or not np.isfinite(scores).all()
        or type(yes) is not np.ndarray
        or yes.dtype != np.bool_
        or yes.shape != (8, 4, 2)
    ):
        raise ValueError("Expected 33 paths with paired decisions")
    for flag in (shared, near, boundary):
        if (
            type(flag) is not np.ndarray
            or flag.dtype != np.bool_
            or flag.shape != (8, 4)
            or flag.sum() != 4
        ):
            raise ValueError("Invalid registered group")
    if (shared | near | boundary).sum() != 12:
        raise ValueError("Overlapping groups")
    both = shared | near
    different = yes[..., 0] != yes[..., 1]
    if different[both].any() or not different[boundary].all():
        raise ValueError("Invalid registered group semantics")
    series = (
        (8, 27, near, None),
        (27, 28, boundary, None),
        (2, 27, both, 29),
        (24, 27, both, 30),
        (26, 27, both, 31),
        (8, 27, both, 32),
    )
    return [
        _one(scores.reshape(33, 32, 2), yes.reshape(32, 2), mask.ravel(), a, b, m)
        for a, b, mask, m in series
    ]


def report(folder, seal):
    detailed = json.loads((folder / "detail.json").read_text())
    if detailed.get("seal") != seal or not detailed.get("crossing", {}).get("restored"):
        raise ValueError("The sealed primary replay is required first")
    from rtm_repair_memodaydory_digit_score import report as primary

    if detailed != primary("detail", folder, seal):
        raise ValueError("Primary verification failed")
    from rtm_repair_memodaydory_digit_prepare import TEST, targets

    raw = io.load(folder / "digit.json", seal)
    return {
        "registration": REG,
        "seal": seal,
        "syntheticSeal": "460e0462ff38b497f31021b477723cb71aa769dccf0b5b15a090adad9e0e0a5d",
        "keys": list(KEYS),
        "verified": True,
        "rows": compare(
            raw["scores"], targets(TEST)[0], raw["shared"], raw["near"], raw["boundary"]
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            report(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, allow_nan=False
        )
    )
