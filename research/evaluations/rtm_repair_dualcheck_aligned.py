"""R6853. Pre-outcome correction of misplaced ticket indices in R6852."""

import numpy as np
import rtm_repair_dualcheck_policy as policy

src = policy.src
io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6853, "aligned")


def report():
    a = io.load(src.DEST, PINS[6851])
    previous = io.load(src.file(6852, "policy"), PINS[6852])
    prob = io.load(src.prior.file(6847, "policy"), PINS[6847])["probability"]
    dist, weight = policy.learn(a["history"])
    updated = {
        "probability": prob,
        "dist": dist,
        "weight": weight,
        **policy.choose(dist, prob, a["ticketPair"]),
    }
    for key in ("dist", "weight", "probability", "skip"):
        np.testing.assert_array_equal(updated[key], previous[key])
    changed = {
        k: int(np.count_nonzero(updated[k] != previous[k])) for k in ("select", "other")
    }
    return {
        "run": 6853,
        "registration": REG,
        "sources": [PINS[n] for n in (6847, 6851, 6852)],
        "models": src.MODELS,
        "readers": src.READERS,
        "methods": src.METHODS,
        "scenarios": src.SCENARIOS,
        "changed": changed,
        "layout": "Supersedes invalid R6852 before scoring. Panel, schedule, model, reader, method, ticket and path preserved when gathering conditional forecasts. Other adds hypothetical reply XOR. No current response accessed.",
    }, updated


if __name__ == "__main__":
    io.save(DEST, *report())
