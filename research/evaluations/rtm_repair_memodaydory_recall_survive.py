"""Replay frozen, identical early answers without pretending to measure savings."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io

REG = "771a650f221dc92f2240dceec13e8226b87347e9"
READOUT = "779114ea64f7b8f6cca738f764b5308c35bae3718044fa78877c69b1af4c3c82"
ARMS = (0, 2, 3, 4, 5, 6)


def decide(o, g):
    if (
        o.shape != (*g.shape, 2)
        or not np.isfinite(o).all()
        or not np.isfinite(g).all()
        or (abs(g) > 1).any()
        or ((g != 0) & (abs(g) < 0.25)).any()
    ):
        raise ValueError("Invalid orientation or gate")
    strong = abs(o) >= 0.25
    move = ~strong & strong[..., ::-1] & (g[..., None] != 0)
    bit = np.where(move, (o[..., ::-1] > 0) ^ (g[..., None] > 0), o > 0)
    keep = ~(strong | move)
    if ((g != 0) & (keep[..., 0] != keep[..., 1])).any():
        raise ArithmeticError("Active incomplete pair")
    return bit, strong, move, keep


def replay(o, g, scores, yes, layout):
    if (
        g.shape != (8, 4)
        or scores.shape != (10, 8, 4, 2)
        or not np.isfinite(scores).all()
        or yes.dtype != bool
        or yes.shape != (8, 4, 2)
        or layout.shape != g.shape
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
    ):
        raise ValueError("Malformed replay")
    bit, strong, move, keep = decide(o, g)
    eligible = keep.all(-1) & (g != 0)
    out = {}

    def result(k):
        before = scores[k] > 0
        pred = np.where(keep, before, bit)
        if ((pred != out[0]) & ~eligible[..., None]).any():
            raise ArithmeticError("Unexplained disagreement outside surviving pairs")
        out[k] = pred
        right = pred == yes
        return {
            "hits": int(right.sum()),
            "both": int(right.all(-1).sum()),
            "eligibleHits": int(right[eligible].sum()),
            "fixed": np.argwhere(right & (before != yes)).tolist(),
            "lost": np.argwhere(~right & (before == yes)).tolist(),
            "scenarioHits": [int(right[layout // 4 == i].sum()) for i in range(8)],
        }

    out[0] = np.where(keep, scores[0] > 0, bit)
    rows = {str(k): result(k) for k in ARMS}
    diff = {
        str(k): {
            "fixed": np.argwhere((out[2] == yes) & (out[k] != yes)).tolist(),
            "lost": np.argwhere((out[2] != yes) & (out[k] == yes)).tolist(),
        }
        for k in ARMS
    }
    return {
        "paths": rows,
        "candidateVs": diff,
        "early": np.argwhere(strong).tolist(),
        "transferred": np.argwhere(move).tolist(),
        "kept": np.argwhere(keep).tolist(),
        "survivingPairs": int(keep.all(-1).sum()),
        "activeSurvivors": np.argwhere(eligible).tolist(),
        "earlyErrors": int(((bit != yes) & strong).sum()),
        "transferErrors": int(((bit != yes) & move).sum()),
        "rows": keep.sum((1, 2)).tolist(),
        "rowLayers": int(9 * keep.sum()),
        "advantage": rows["2"]["hits"] - max(rows[str(i)]["hits"] for i in (0, 3, 4)),
    }


def report(folder, seal):
    from rtm_repair_memodaydory_recall_floor import report as prior

    if json.loads((folder / "floor.json").read_text()) != json.loads(
        json.dumps(prior(folder, seal), allow_nan=False)
    ):
        raise ValueError("Unverified resource audit")
    import torch
    from rtm_repair_memodaydory_recall_prepare import TEST, design, targets
    from rtm_repair_memodaydory_relay_model import _early

    f = io.ROOT / "rtm-dory2-refresh-5d6c6af97" / "readout.npz"
    if io.sha(f) != READOUT:
        raise ValueError("Unexpected training source")
    raw = io.load(folder / "recall.json", seal)
    with np.load(f, allow_pickle=False) as z:
        theta = torch.from_numpy(z["orientation"])
        with np.load(
            io.ROOT / "rtm-dory2-recall-0aded71f4" / "weight.npz", allow_pickle=False
        ) as w:
            np.testing.assert_array_equal(z["relation"], w["weight"])
    reads = []
    for h, z, g in zip(raw["h42"][0], raw["raw"][2], raw["gate"][2], strict=True):
        bits, immediate, transfer, score, _ = _early(
            torch.from_numpy(h), theta, torch.from_numpy(z), True
        )
        point = score.numpy().reshape(4, 2)
        checks = decide(point, g)
        for a, b in zip(checks[:3], (bits, immediate, transfer), strict=True):
            np.testing.assert_array_equal(a.ravel(), b.numpy())
        reads.append(point)
    obs = replay(
        np.stack(reads),
        raw["gate"][2],
        raw["scores"],
        targets(TEST)[0],
        design(TEST)[1],
    )
    return {"registration": REG, "readout": READOUT, "seal": seal, **obs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("seal")
    args = parser.parse_args()
    print(json.dumps(report(args.folder, args.seal), allow_nan=False, sort_keys=True))
