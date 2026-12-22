"""R8180. Evaluate the posted rush actions under actual service changes."""

import numpy as np
import rtm_repair_memofollowuse_policy as p
from rtm_repair_memofollowuse_metrics import metrics
from rtm_repair_memolinkexpand_metrics import _targets

io, PINS = p.io, p.PINS
LOCK = "a41d894f874870b5dd00e37cddee39778de3079bfea6fb632909bd0bcb033f17"
COMMIT = "bd46946524f30a21d87e17a01c919a2bf788e79b"
DEST = p.file(8180, "score")


def report():
    if PINS[8179] != LOCK:
        raise ValueError("Expected locked actions")
    y = io.load(p.DEST, LOCK)
    d = io.load(p.source.DEST, PINS[8167])
    z = io.load(p.previous.file(8177, "score"), PINS[8177])
    index = y["index"]
    states = np.stack(
        [_targets(z[k], z["code"]) for k in ("state", "nextState")], axis=1
    )
    table = np.take_along_axis(d["target"], p.ordering(d["bits"][128:]), axis=1)
    truth = table[index[:, None, None], states[:, :, None] + np.array([0, 4])].astype(
        bool
    )
    kind = d["kind"][128:][index]
    return {
        "run": 8180,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[8167], PINS[8177], LOCK],
        "layout": "32768 rush decisions for each method. Paired resampling over 32 streams conditional on fixed wording. Point, independent and joint distributions.",
    }, dict(states=states, kind=kind, truth=truth, **metrics(y["answers"], truth, kind))


if __name__ == "__main__":
    io.save(DEST, *report())
