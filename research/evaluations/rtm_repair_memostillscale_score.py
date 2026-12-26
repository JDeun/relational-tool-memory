"""R8369. Score training-calibrated reads using only the observed first response."""

import numpy as np
import rtm_repair_memostillscale_policy as p
from rtm_repair_memostillprobe_metrics import calibrated

io, PINS = p.io, p.PINS
DEST = p.file(8369, "score")
LOCK = "1b078425bed9ceef10c4635a332e2956e86bd1f2293e7642331ea0a6108382b1"
COMMIT = "7f403814b393f9edf8051a8d92de3a4b5d976b1c"


def one(a, z, j):
    keep, reply = z["keep"], z["reply"]
    if keep.shape != (256, 8) or keep.dtype.kind != "b" or not (keep.sum(1) == 7).all():
        raise ValueError("Expected seven unqueried states per request")
    if (
        reply.shape != (256,)
        or reply.dtype.kind not in "iu"
        or not np.isin(reply, (0, 1)).all()
    ):
        raise ValueError("Expected one binary response per request")
    chosen = a["actions"][j, np.arange(256), :, reply]
    mismatch = chosen != z["target"][:, None, :, None]
    success = ~(mismatch & keep[:, None, :, None]).any(axis=2)
    return {"success": success, **calibrated(success, z["group"])}


def report():
    if PINS.get(8368) != LOCK:
        raise ValueError("Unfrozen calibration or predictions")
    a = io.load(p.DEST, LOCK)
    z = io.load(p.h.p.file(8354, "score"), PINS[8354])
    return {
        "run": 8369,
        "registration": p.REG,
        "sources": [PINS[8354], PINS[8368]],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": p.NAMES,
        "layout": "Success on all seven unqueried rows. Fixed scales and a 9:1 primary mixture of valid and reversed histories.",
    }, p.stack([one(a, z, j) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())
