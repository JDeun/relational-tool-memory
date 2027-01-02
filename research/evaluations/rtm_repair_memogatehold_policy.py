"""R7984. Apply the immutable suppression gate on the independent panel."""

import numpy as np
import rtm_repair_memogatehold_data as src
import rtm_repair_memogatelearn_policy as gate
import rtm_repair_memotransfercheck_policy as old

io, PINS = src.io, src.PINS
DEST = src.file(7984, "policy")


def policy(d, raw, prior, fitted):
    # All masks are applied to the same pre-MLP state on the GPU.
    # Keep the selected action index separate from the underlying votes.
    np.testing.assert_array_equal(d["gateWeights"], fitted["weights"])
    x = old.readers(d, raw, prior)
    x["profile"] = gate.audits()[2]
    x["actions"] = gate.apply(d, x, d["gateWeights"])
    return x


def report():
    raw = [
        io.load(src.file(7982 + i, m), PINS[7982 + i]) for i, m in enumerate(src.MODELS)
    ]
    prior = [
        io.load(gate.src.baseline.file(7946 + i, m), PINS[7946 + i])
        for i, m in enumerate(src.MODELS)
    ]
    return {
        "run": 7984,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7946, 7947, 7978, 7981, 7982, 7983)],
        "readers": old.METHODS,
        "methods": gate.METHODS,
        "layout": "Actual frozen votes, plus conditional, magnitude-only and all-example actions on the new panel. No training or validation label used at selection time.",
    }, policy(io.load(src.DEST, PINS[7981]), raw, prior, io.load(gate.DEST, PINS[7978]))


if __name__ == "__main__":
    io.save(DEST, *report())
