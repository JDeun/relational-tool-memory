"""Post-hoc diagnostic for a fixed delayed gate. Never select a new threshold."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_cut_run as run


def describe(score, amp):
    w = score[:, 0]
    b = score[:, 1]
    active = amp[:, 0] != 0
    delta = abs(w - b)
    slack = abs(abs(b) - run.THRESHOLD)
    enter = (abs(w) >= run.THRESHOLD) & (abs(b) < run.THRESHOLD)
    lost = (abs(b) >= run.THRESHOLD) & (abs(w) < run.THRESHOLD)
    if np.any((enter | lost) & (delta < slack)):
        raise ArithmeticError("Threshold crossing contradicts the measured movement")
    return {
        "written": int(active.sum()),
        "reachesDistance": int(((delta >= slack) & active).sum()),
        "addedExit": int(enter.sum()),
        "lostExit": int(lost.sum()),
        "medianDistance": float(np.median(slack[active])),
        "medianMovement": float(np.median(delta[active])),
        "maxMovement": float(delta.max()),
        "signChanges": int(((w > 0) != (b > 0)).sum()),
    }


def audit(folder, parent, seal):
    run.load(folder, parent)
    x = run.load(folder, seal, parent)
    out = {"training": parent, "seal": seal}
    for name in run.TOL:
        out[name] = [
            describe(x[f"{name}_{p}_cut_score"], x[f"{name}_{p}_cut_amp"])
            for p in range(len(run.PLANS))
        ]
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), *sys.argv[2:]), sort_keys=True, allow_nan=False
        )
    )
