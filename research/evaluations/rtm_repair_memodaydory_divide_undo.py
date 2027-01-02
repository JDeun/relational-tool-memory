"""Audit bitwise undo of active paired writes after the full 27-path audit."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_undo as undo
from rtm_repair_memodaydory_undo_check import verify

REG = "63a2f1812c9b8076226bf592c5dd35a2ad780ea6"


def measure(x, plan, post, early, enabled):
    if (
        enabled.dtype != np.bool_
        or enabled.ndim != 1
        or not enabled.any()
        or x.ndim != 3
        or x.shape[:2] != (len(enabled), 2)
        or any(
            t.dtype != np.float32 or t.shape != x.shape or not np.isfinite(t).all()
            for t in (x, plan, post, early)
        )
    ):
        raise ValueError("Invalid paired trace")
    if (
        plan[:, 0].tobytes() != (-plan[:, 1]).tobytes()
        or plan[~enabled].any()
        or x[~enabled].tobytes() != post[~enabled].tobytes()
        or (post - x).tobytes() != early.tobytes()
    ):
        raise ValueError("Wrong direction, inactive state or actual change")
    x, plan, post, early = (t[enabled] for t in (x, plan, post, early))
    step = plan[:, 0].copy()
    written, naive, mask, saved = undo.apply(x, step)
    if written.tobytes() != post.tobytes() or not verify(
        x, step, post, naive, mask, saved
    ):
        raise ValueError("Forward replay mismatch")
    if undo.restore(post, step, mask, saved).tobytes() != x.tobytes():
        raise ValueError("Undo mismatch")
    count = (x.view(np.uint32) != naive.view(np.uint32)).sum((1, 2))
    drift = (post.astype(float) - x.astype(float)).sum(1)
    return {
        "pairs": len(x),
        "untouched": int((~enabled).sum()),
        "vanished": int(((plan != 0) & (early == 0)).sum()),
        "driftCoordinates": int((drift != 0).sum()),
        "maxDrift": float(np.max(abs(drift))),
        "lost": int(count.sum()),
        "lostPairs": int((count > 0).sum()),
        "maxReverseError": float(np.max(abs(x.astype(float) - naive.astype(float)))),
        "snapshotBytes": x.nbytes,
        "correctionBytes": mask.nbytes + saved.nbytes,
        "stepAndCorrectionBytes": step.nbytes + mask.nbytes + saved.nbytes,
        "restored": True,
        "verified": True,
    }


def audit(folder, seal):
    from rtm_repair_memodaydory_divide_score import report

    detailed = json.loads((folder / "detail.json").read_text())
    if (
        detailed.get("seal") != seal
        or detailed != report("detail", folder, seal)
        or not detailed["crossing"]["restored"]
    ):
        raise ValueError("Require the full verified primary report first")
    raw = io.load(folder / "divide.json", seal)
    enabled = raw["signal"].reshape(32)
    if enabled.sum() != 24:
        raise ValueError("Expected 24 active pairs")

    def pairs(a):
        return a.reshape(32, 2, 3072)

    return {
        "seal": seal,
        "registration": REG,
        "paths": {
            str(i + 19): measure(
                pairs(raw["xend"]),
                pairs(raw["planned"][i]),
                pairs(raw["post"][i]),
                pairs(raw["early"][5 + i]),
                enabled,
            )
            for i in range(3)
        },
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, allow_nan=False
        )
    )
