"""R6241. Freeze one causal inspection decision for each visible case and state."""

import numpy as np
import rtm_repair_timing_train as train

io = train.io
PINS = train.PINS
fresh = train.fresh
DEST = train.data.file(6241, "timing-plan")
METHODS = ("horizon12", "horizon4", "uncertain", "fixed")


def policies(p, values):
    f = train.inputs(p)
    purchase = []
    for horizon in (12, 4):
        row = []
        for j in range(4):
            skip, buy = train.estimates(f, values[horizon - j - 1], j == 3)
            # Costs within 1e-12 are numerical ties.
            row.append((j == 3) | (skip - buy > 1e-12))
        purchase.append(row)
    ambiguous = (p >= 0.25) & (p <= 0.75)
    other = np.broadcast_to(ambiguous[:, None], f[0].shape)
    purchase.append([other, other, other, np.ones_like(other)])
    return np.array(purchase)


def report():
    t = io.load(train.DEST, PINS[6240])
    x = io.load(fresh.policy.DEST, PINS[6226])
    out = {}
    for pre in train.data.COHORTS:
        out[pre + "_buy"] = policies(x[pre + "_p"], t["values"])
    return {
        "run": 6241,
        "registration": train.REG,
        "sources": [PINS[6240], PINS[6226]],
        "methods": METHODS[:3],
        "layout": "Buy only if a ticket is available. Method, position in current four, current visible observation and prior state. No future sequence inputs.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
