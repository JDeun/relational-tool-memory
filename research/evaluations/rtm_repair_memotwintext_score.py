"""R8339. Read the selected branch and compare all thirteen one-query strategies."""

import numpy as np
import rtm_repair_memotwintext_policy as p
from rtm_repair_memotwin_metrics import metrics

io, PINS = p.io, p.PINS
DEST = p.file(8339, "score")
LOCK = "394f27f8d98ac3455ef363ff5c04897520fd7052fea7bbb9f0effddfb257c0d3"
COMMIT = "ff887c3b455bb630ef79dc37077ef2268d9ca0a8"


def evaluate(actions, z, j):
    current = actions[np.arange(128), z["reply"]]
    matches = current == z["target"][..., None]
    success = (matches | ~z["keep"][..., None]).all(1)
    p.eq(success[:, 0], z["success"][j, :, 2])
    p.eq(success[:, 4], z["success"][j, :, 1])
    p.eq(matches[:, :, 2].all(1), z["success"][j, :, 0])
    return {"success": success, **metrics(success, z["group"], z["near"])}


def report():
    if LOCK != PINS[8338]:
        raise ValueError("Unfrozen predictions")
    a = io.load(p.DEST, LOCK)
    z = io.load(p.p.file(8336, "score"), PINS[8336])
    rows = [evaluate(a["actions"][j], z, j) for j in range(2)]
    return {
        "run": 8339,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8336, 8338)],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": p.NAMES,
        "layout": "Require all seven unqueried actions, including for the zero-response control. Compare soft to the next six arms and the best of the remaining six.",
    }, p.h.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
