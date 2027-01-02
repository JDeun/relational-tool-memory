"""R6405. Contrast post-write decisions with equal-tail pure reads."""

import numpy as np
import rtm_repair_focus_score as score

policy = score.policy
io = score.io
PINS = score.PINS
DEST = score.data.file(6405, "matched")


def report():
    raw = io.load(score.DEST, PINS[6402])
    p = io.load(policy.DEST, PINS[6400])
    weighted = raw["rate"][:, :, :, :, -1]
    fixed = weighted[:, :, policy.MATCH]
    active = weighted[:, :, 0]
    change = active - fixed.max(2)
    gap = score.average(active[..., 0]) - score.average(fixed[..., 0]).max(2)
    checks = np.stack(
        [(gap >= 0.01 - 1e-12).all(-1), change[..., 1:].min((-1, -2)) >= -0.02 - 1e-12],
        -1,
    )
    acc = (1 + (np.sign(p["pure"]) * (1 - 2 * raw["topic"])).mean(-1)) / 2
    return {
        "run": 6405,
        "registration": policy.CONTROL_REG,
        "sources": [PINS[n] for n in (6400, 6402)],
        "layout": "Active write minus better fixed write with external orientation. Same matrices and one extra last-layer calculation per request. Aggregate compares against the best single reader on that environment group.",
    }, {"text": acc, "gap": gap, "difference": change, "checks": checks}


if __name__ == "__main__":
    io.save(DEST, *report())
