"""R6717. Evaluate a fixed bit budget with several available questions."""

import numpy as np
import rtm_repair_bitprobe_predict as pred
from rtm_repair_drift_score import edge
from rtm_repair_rebind_score import mean

src = pred.src
io = src.io
PINS = src.PINS
DEST = src.file(6717, "score")
FREEZE = "3b373180b5c5c8bde0a93866c7917f5f2511647c"


def report():
    w = io.load(src.DEST, PINS[6715])
    u = io.load(pred.DEST, PINS[6716])
    dist = src.old.load(6441, "source-mass")
    topic = src.old.load(6596, "replica-score")["topic"][w["ticket"]]
    coeff = np.stack([edge(dist, x, topic) for x in w["clean"]])
    on = w["onset"][..., None]
    off = w["end"][..., None]
    t = np.arange(720)
    middle = (t >= on) & (t < off)
    settled = (t >= on + 48) & (t < off)
    after = (t >= off) & (t < off + 48)
    pay = 0.61375 + 0.21375 * u["action"] * coeff
    mass = np.moveaxis(u["prob"], -1, 2)
    return {
        "run": 6717,
        "registration": src.REG,
        "freeze": PINS[6716],
        "commit": FREEZE,
        "sources": [PINS[k] for k in (6441, 6596, 6715, 6716)],
        "rules": pred.RULES,
        "layout": "Expected recovery by reader, policy, mechanism, group and path. State masses by policy, mechanism, state, group and path. Bin purchases counted on all 720 steps.",
    }, {
        "full": pay.mean(-1),
        "middle": mean(pay, middle),
        "after": mean(pay, after),
        "settled": mean(mass, settled),
        "returned": mean(mass, after),
        "binCount": (u["ask"] == 1).sum(-1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
