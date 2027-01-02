"""R6671. Summarize the challenge without upgrading an exploratory finding."""

import numpy as np
import rtm_repair_orderprobe_expanded as wide

data = wide.data
io = data.io
PINS = data.PINS
DEST = data.file(6671, "challenge")


def report():
    full = io.load(wide.DEST, PINS[6669])
    leave = io.load(data.file(6670, "leave"), PINS[6670])
    x = full["gap"][..., 0, :]
    now = x[:, :, :2]
    valid = full["eligible"][..., 1]
    eligible = np.where(valid[..., None], full["gap"][..., 1, :], 0.0)
    deleted = leave["gap"].mean((1, 3))
    return {
        "run": 6671,
        "registration": wide.sweep.REG,
        "sources": [PINS[6669], PINS[6670]],
        "layout": "Internal minus stronger direct envelope. Means by model, condition, fixed or variable threshold. Counts over primary 8 cells per backbone. Valid sums over eligible cells only at the one percent cap. Leave axis indexes the excluded pair.",
    }, {
        "gap": x.mean((1, 3)),
        "win": (now > 1e-12).sum((1, 2, 3)),
        "onePoint": (now >= 0.01 - 1e-12).sum((1, 2, 3)),
        "validCount": valid.sum((1, 3)),
        "validSum": eligible.sum((1, 3)),
        "leave": deleted,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
