"""R6213. Register four observation-independent phases with exactly 32 checks."""

import numpy as np
import rtm_repair_match_plan as match

active = match.active
plan = match.plan
io = match.io
PINS = match.PINS
REG = "1c63b3bef37e7eb39796a4e56dc14d7bcc65d0ee"
DEST = plan.base.data.file(6213, "quota-plan")


def report():
    a = io.load(plan.DEST, PINS[6200])
    mask = np.arange(128) % 4 == np.arange(4)[:, None]
    return {
        "run": 6213,
        "registration": REG,
        "sources": [PINS[6200], PINS[6208]],
        "readers": match.READERS,
        "layout": "Timing (early, late), scenario including initial orientation, phase, time. Mask is independent of request and response.",
    }, {"world": a["world"][1:], "mask": mask, "grid": a["grid"]}


if __name__ == "__main__":
    io.save(DEST, *report())
