"""R5593. Repeat both the constrained fit and matched direction test at tighter tolerance."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_hypothesis_direction as s
import torch

DIRECTION = "3e799866797fac743727f490271eceb2bd16e6e2b81af0fc5396ead7c231eb18"
DEST = (
    s.s.prev.source.ROOT
    / "rtm-autoresearch-5593-confirmation-hypothesis-precision.json"
)


def compare(old, new):
    left, right = (np.array(x["means"]) for x in (old, new))
    if (
        left.ndim != 1
        or left.shape != right.shape
        or not np.isfinite([left, right]).all()
    ):
        raise ValueError("Unaligned scores")
    old_diff = left[0] - left[1:]
    new_diff = right[0] - right[1:]
    changed = np.sign(old_diff) != np.sign(new_diff)
    return {
        "maxScoreChange": float(abs(left - right).max()),
        "delta": (right - left).tolist(),
        "changed": (np.flatnonzero(changed) + 1).tolist(),
        "changedAboveThreshold": (
            np.flatnonzero(changed & (abs(old_diff) >= 1e-8)) + 1
        ).tolist(),
        "harmDelta": (np.asarray(new["harm"]) - np.asarray(old["harm"])).tolist(),
    }


def report(root):
    assert s.s.prev.source.sha(s.DEST) == DIRECTION
    direction = json.loads(s.DEST.read_text())
    assert direction["source"] == s.LOCK and direction["registration"] == s.REG
    old = json.loads(s.s.DEST.read_text())
    assert old["names"] == list(s.s.NAMES) and direction["names"] == list(s.NAMES)
    new = s.run(root, 1e-12)
    new["originalNames"] = s.s.NAMES
    new["comparisonSource"] = DIRECTION
    new["maxCoefficientChange"] = float(
        abs(np.array(new["beta"]) - np.array(old["beta"])).max()
    )
    stable = True
    for name in ("R5264", "R5473"):
        v = new[name]
        w = v["original"]
        w["pass"] = bool(
            new["solved"] and not w["harm"][0] and w["means"][0] > v["required"]
        )
        v["comparison"] = {
            "original": compare(old[name], w),
            "direction": compare(direction[name], v),
            "originalPassChanged": w["pass"] != old[name]["pass"],
            "directionChanged": v["stable"][0] != direction[name]["stable"][0],
        }
        result = v["comparison"]
        stable = stable and not (
            result["original"]["changedAboveThreshold"]
            or result["direction"]["changedAboveThreshold"]
            or result["originalPassChanged"]
        )
    return {
        "run": 5593,
        "precisionPrediction": bool(stable and new["solved"]),
        "selectionChanged": new["selection"] != direction["selection"],
        **new,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    doc = report(p.parse_args().root)
    s.s.s.r.pool.prev.cache.write(DEST, doc)
    print(doc["solved"], doc["precisionPrediction"], doc["pass"])
