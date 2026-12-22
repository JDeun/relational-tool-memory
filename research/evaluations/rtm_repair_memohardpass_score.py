"""R8264. Test internal application of the best reply-compatible case."""

import numpy as np
import rtm_repair_memohardpass_policy as p
from rtm_repair_memohardpass_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "LOCK8263"
COMMIT = "COMMIT8263"
DEST = p.file(8264, "score")


def report():
    if PINS.get(8263) != LOCK:
        raise ValueError("Forced decisions not frozen")
    h = io.load(p.DEST, LOCK)
    z = io.load(p.p.file(8258, "score"), PINS[8258])
    a = np.stack(
        [v[np.arange(2)[:, None], np.arange(128), z["reply"]] for v in h["actions"]]
    )
    return {
        "run": 8264,
        "registration": p.REG,
        "sources": [PINS[8258], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Forced selection minus adaptive, noQuery, same rule read and strongest same-history direct.",
    }, metrics(a, z["target"], z["keep"], z["group"])


if __name__ == "__main__":
    io.save(DEST, *report())
