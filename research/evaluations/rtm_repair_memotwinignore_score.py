"""R8342. Grade selective release on the seven unqueried states."""

import numpy as np
import rtm_repair_memotwinignore_policy as p
from rtm_repair_memotwinignore_metrics import metrics

h, io, PINS = p.h, p.io, p.PINS
DEST = p.file(8342, "score")
LOCK = "48456917943a61f8a270751ae4d7f456d9d1a6c239c8365b6fd989a48051acab"
COMMIT = "ff887c3b455bb630ef79dc37077ef2268d9ca0a8"


def one(a, z, j):
    keep = z["keep"]
    if keep.shape != (128, 8) or keep.dtype.kind != "b" or not (keep.sum(1) == 7).all():
        raise ValueError("Expected seven unqueried states per request")
    i = np.arange(128)
    action = a["actions"][j, i, :, z["reply"]]
    release = a["release"][j, i, :, z["reply"]]
    correct = action == z["target"][:, None, :, None]
    success = (correct | ~keep[:, None, :, None]).all(axis=2)
    released = (release & keep[:, None, :]).sum(axis=(0, 2))
    return {"success": success, "released": released, **metrics(success, z["group"])}


def report():
    if PINS.get(8341) != LOCK:
        raise ValueError("Unfrozen release policy")
    a = io.load(p.DEST, LOCK)
    z = io.load(h.p.file(8336, "score"), PINS[8336])
    return {
        "run": 8342,
        "registration": p.REG,
        "sources": [PINS[8336], PINS[8341]],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Valid and reversed histories. Success requires all seven unseen states. Released counts are out of 896 unseen states per history.",
    }, h.stack([one(a, z, j) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())
