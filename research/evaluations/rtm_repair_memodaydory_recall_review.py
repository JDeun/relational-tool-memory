"""Collect the post-audit comparison, active gates and exact state repairs."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_recall_atlas import summarize
from rtm_repair_memodaydory_recall_restore import restore
from rtm_repair_memodaydory_recall_survive import report as replay

SEAL = "24c68f9ef06fa5ead0509b16adbdd5de61aa38f53f3160a3c98c6e5f9359e909"


def report(folder):
    if json.loads((folder / "survive.json").read_text()) != json.loads(
        json.dumps(replay(folder, SEAL), allow_nan=False)
    ):
        raise ValueError("Incomplete or inconsistent upstream audits")
    from rtm_repair_memodaydory_recall_prepare import TEST, design, targets

    data = io.load(folder / "recall.json", SEAL)
    layout = design(TEST)[1]
    yes, conflict, english = targets(TEST)
    atlas = summarize(data["scores"], yes, layout)
    detail = json.loads((folder / "detail.json").read_text())["cells"]
    if (
        atlas["hits"] != detail["overall"]["hits"]
        or atlas["wholePairs"] != detail["overall"]["both"]
    ):
        raise ArithmeticError("Independent totals disagree")
    trace = {}
    for j in range(10):
        h, delta = (data[k][j].reshape(64, -1) for k in ("h42", "delta"))
        trace[str(j)] = restore(h, delta)
    pairs = []
    for b, p in np.ndindex(8, 4):
        code = int(layout[b, p])
        pairs.append(
            {
                "scenario": code // 4,
                "batch": b,
                "pair": p,
                "english": bool(english[b, p]),
                "conflict": bool(conflict[b, p]),
                "yes": yes[b, p].tolist(),
                "flags": [
                    k
                    for k in ("numeric", "signal", "near", "shared", "boundary")
                    if data[k][b, p]
                ],
                "gate": float(data["gate"][2, b, p]),
                "relation": float(data["raw"][2, b, p]),
                "margins": data["scores"][:, b, p].tolist(),
            }
        )
    return {
        "seal": SEAL,
        "atlas": atlas,
        "states": trace,
        "pairs": pairs,
        "sameBitsVsZero": int(
            np.count_nonzero((data["scores"][2] > 0) == (data["scores"][0] > 0))
        ),
        "sameBytesVsZero": int(
            np.count_nonzero(
                data["scores"][2].view(np.uint32) == data["scores"][0].view(np.uint32)
            )
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(report(Path(sys.argv[1])), sort_keys=True, indent=2, allow_nan=False)
    )
