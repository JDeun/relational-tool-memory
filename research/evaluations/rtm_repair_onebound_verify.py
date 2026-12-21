"""R7251. Recount individual matched opportunities and weighted ceilings."""

import numpy as np
import rtm_repair_onebound_score as score
from rtm_repair_onebound_check import audit
from rtm_repair_stopaudit_verify import compare

p, io, PINS = score.p, score.io, score.PINS
DEST = p.file(7251, "verify")


def report():
    check = [audit(*args) for args in p.inputs()]
    expected = {k: np.stack([r[k] for r in check]) for k in check[0]}
    compare(io.load(score.DEST, PINS[7250]), expected)
    return {
        "run": 7251,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7250)],
        "layout": "Independently checked the chosen direct gains and the upper bounds. Flags apply to the individual comparator on each panel only.",
    }, {**expected, "below": expected["upper"] < 0.01 - 1e-12}


if __name__ == "__main__":
    io.save(DEST, *report())
