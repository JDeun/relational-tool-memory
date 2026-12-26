"""R8321. Joint permission and action scores for each writing path."""

import numpy as np
import rtm_repair_memotimeact_policy as p
from rtm_repair_memotimeact_metrics import metrics

io, PINS = p.io, p.PINS
DEST = p.file(8321, "score")
LOCK = "8316431b6c2f216029323048f9ff75f49709bd40b68859c4d86743dced00eddd"
COMMIT = "92a239b6391c7138d8483c727177ee3fe03ba9fd"


def report():
    if PINS[8320] != LOCK:
        raise ValueError("Missing action lock")
    a = io.load(p.DEST, LOCK)
    z = io.load(p.p.file(8318, "score"), PINS[8318])
    gate = io.load(p.h.DEST, PINS[8317])
    truth = io.load(p.p.p.file(8276, "score"), PINS[8276])
    rows = []
    for j in range(2):
        pos = a["position"][j]
        allow = gate["allow"][j, z["ix"], 0]
        actions = a["actions"][j, z["ix"][:, :, 1], truth["reply"][j, :, None]]
        target = truth["target"][np.arange(128), pos]
        rows.append(metrics(allow, actions, target, z["noun"], z["verb"]))
    return {
        "run": 8321,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8276, 8317, 8318, 8320)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Score a pair once, requiring both decisions and the action on the permitted input.",
    }, p.h.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
