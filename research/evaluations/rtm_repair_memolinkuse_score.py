"""R8159. Grade the combined evidence and quantity choices on two time points."""

import numpy as np
import rtm_repair_memolinkuse_policy as p
from rtm_repair_memolinkexpand_metrics import _targets
from rtm_repair_memolinkuse_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "LOCK8158"
COMMIT = "COMMIT8158"
DEST = p.file(8159, "score")


def report():
    if PINS[8158] != LOCK:
        raise ValueError("Expected frozen transfer")
    h = io.load(p.DEST, LOCK)
    d = io.load(p.source.DEST, PINS[8143])
    z = io.load(p.previous.file(8156, "score"), PINS[8156])
    code = z["code"]
    truth = np.stack([_targets(z[k], code) for k in ("state", "nextState")], -1)
    return {
        "run": 8159,
        "registration": p.REG,
        "sources": [PINS[8143], PINS[8156], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Both requested amounts must be right per display and time point. 8192 cases and 32768 presentations per wording and model. Paired intervals over service pairs within language.",
    }, dict(truth=truth, **metrics(truth, d["target"], code, h))


if __name__ == "__main__":
    io.save(DEST, *report())
