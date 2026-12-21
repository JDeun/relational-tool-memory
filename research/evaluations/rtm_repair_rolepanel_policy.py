"""R7015. Use the previously frozen slope and evidence matrices on a new panel."""

import numpy as np
import rtm_repair_rolepanel_data as src
import rtm_repair_roletrust_policy as dev

io, PINS = src.io, src.PINS
DEST = src.file(7015, "policy")


def locked(panel, dev_coef, dev_weights):
    for key, expected in (("coef", dev_coef), ("weights", dev_weights)):
        if not np.array_equal(panel[key], expected) or not np.isfinite(expected).all():
            raise ValueError("Changed readout before transfer")


def report():
    panel = io.load(src.DEST, PINS[7012])
    past = io.load(dev.DEST, PINS[7009])
    old = io.load(src.dev.DEST, PINS[7000])
    locked(panel, past["coef"], old["weights"])
    captures = [
        io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7013)
    ]
    out = dev.decisions(panel, captures, panel["coef"], past["grid"])
    return {
        "run": 7015,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7000, 7009, 7012, 7013, 7014)],
        "methods": dev.METHODS,
        "features": dev.FEATURES,
        "layout": "R7009 layout for the independent R7012 requests. Both sign and role fits are frozen. Physical replay evaluated at h=0.9.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
