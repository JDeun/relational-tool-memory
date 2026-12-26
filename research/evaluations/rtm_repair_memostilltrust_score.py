"""R8357. Score the observed first reply under a fixed 9:1 history mixture."""

import numpy as np
import rtm_repair_memostilltrust_policy as p
from rtm_repair_memostill_metrics import trust

io, PINS = p.io, p.PINS
DEST = p.file(8357, "score")
LOCK = "228cf19110ae6ddf8b9468cfd6e3bec3a1f2c71a4c9d5366e76df5b302bab811"
COMMIT = "7f403814b393f9edf8051a8d92de3a4b5d976b1c"


def one(a, z, j):
    keep = z["keep"]
    if keep.shape != (256, 8) or keep.dtype.kind != "b" or not (keep.sum(1) == 7).all():
        raise ValueError("Expected seven unqueried states per request")
    selected = a["actions"][j, np.arange(256), :, z["reply"]]
    correct = selected == z["target"][:, None, :, None]
    success = (correct | ~keep[:, None, :, None]).all(axis=2)
    return {"success": success, **trust(success, z["group"])}


def report():
    if PINS.get(8356) != LOCK:
        raise ValueError("Unfrozen history policies")
    a = io.load(p.DEST, LOCK)
    z = io.load(p.h.p.file(8354, "score"), PINS[8354])
    return {
        "run": 8357,
        "registration": p.REG,
        "sources": [PINS[8354], PINS[8356]],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": p.NAMES,
        "layout": "All seven unqueried states correct. Primary reversal rate 0.10. Sensitivity at 0, 0.25, 0.50 and 1 with unchanged policies.",
    }, p.stack([one(a, z, j) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())
