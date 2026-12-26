"""R6160. New tool-pair receipts for the matched and augmented fits."""

import numpy as np
import rtm_repair_balance_policy as policy
import rtm_repair_bridge_execute as runner

data = policy.data
PINS = data.PINS
io = data.io
DEST = data.file(6160, "balance-actions")


def report():
    a = io.load(data.DEST, PINS[6156])
    p = io.load(policy.DEST, PINS[6159])
    rows = [
        runner.execute(a["pair"][data.N :] - 3, f, b, run=data.held.run)
        for f, b in zip(p["first"], p["buy"], strict=True)
    ]
    return {
        "run": 6160,
        "sources": [PINS[6156], PINS[6159]],
        "registration": data.REG,
        "variants": policy.VARIANTS,
        "layout": "First and final repairs by training, model, arm, case, first-field error and verifier flip. Unpurchased report 0 and index -1. Separate text dictionary per training condition.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
